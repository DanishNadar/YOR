from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from yor.core.cameras import CameraPose, robustSimilarity
from yor.core.representation import GeometryBundle, Provenance, Units
from yor.reconstruction.export import exportPointCloud


@dataclass
class DynamicConfig:
    modelId: str = "moge2-vits"
    maxFrames: int = 48
    resolutionLevel: int = 6
    maxSide: int = 640
    flowSampleStep: int = 6
    staticThresholdRelative: float = 0.03
    voxelSize: float = 0.02
    seed: int = 0


# Dense optical flow (DIS) between consecutive frames; used for correspondences and motion segmentation
def denseFlow(previousGray: np.ndarray, currentGray: np.ndarray) -> np.ndarray:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(previousGray, currentGray, None)


def voxelDownsample(points: np.ndarray, colors: np.ndarray, voxelSize: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.floor(points / voxelSize).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sums = np.zeros((len(counts), 3))
    colorSums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    np.add.at(colorSums, inverse, colors.astype(np.float64))
    return sums / counts[:, None], (colorSums / counts[:, None]).astype(np.uint8), counts


# Per-frame metric pointmaps (MoGe) chained by robust 3D–3D alignment of flow correspondences;
# points that disagree with the camera motion are segmented as dynamic. Output is G(x, y, z, t).
def reconstructDynamic(frameDir: Path, frameNames: list[str], timestampsMs: list[float], outputDir: Path, config: DynamicConfig, onProgress: Callable[[int, int], None] | None = None) -> dict:
    from yor.models.registry import getAdapter

    outputDir.mkdir(parents=True, exist_ok=True)
    if len(frameNames) > config.maxFrames:
        keep = np.linspace(0, len(frameNames) - 1, config.maxFrames).round().astype(int)
        frameNames = [frameNames[i] for i in keep]
        timestampsMs = [timestampsMs[i] for i in keep]
    adapter = getAdapter(config.modelId)
    worldFromCamera = CameraPose(np.eye(3), np.zeros(3))
    worldScale = 1.0
    trajectory, perFrame = [], []
    staticPoints, staticColors = [], []
    sequencePositions, sequenceTimes, sequenceLabels, sequenceColors = [], [], [], []
    previous = None
    for index, name in enumerate(frameNames):
        bgr = cv2.imread(str(frameDir / name))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scene = adapter.run(rgb, config.resolutionLevel, config.maxSide)
        height, width = scene.depth.shape
        pointMap = np.full((height, width, 3), np.nan)
        pointMap[scene.mask] = scene.points.positions
        colorImage = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(colorImage, cv2.COLOR_RGB2GRAY)
        dynamicMask = np.zeros((height, width), bool)
        record = {"frame": name, "timestampMs": timestampsMs[index]}
        if previous is not None:
            flow = denseFlow(previous["gray"], gray)
            v, u = np.mgrid[0:height:config.flowSampleStep, 0:width:config.flowSampleStep]
            u2 = np.round(u + flow[v, u, 0]).astype(int)
            v2 = np.round(v + flow[v, u, 1]).astype(int)
            inside = (u2 >= 0) & (u2 < width) & (v2 >= 0) & (v2 < height)
            source = previous["points"][v[inside], u[inside]]
            target = pointMap[v2[inside], u2[inside]]
            finite = np.isfinite(source).all(1) & np.isfinite(target).all(1)
            source, target = source[finite], target[finite]
            if len(source) < 30:
                record["warning"] = "too few correspondences; pose held constant"
                relative = CameraPose(np.eye(3), np.zeros(3))
                scale = 1.0
            else:
                medianDepth = float(np.median(target[:, 2]))
                # target ≈ s R source + t maps previous-camera points into the current camera
                scale, rotation, translation, inliers = robustSimilarity(source, target, config.staticThresholdRelative * medianDepth, seed=config.seed)
                relative = CameraPose(rotation, translation)
                record.update({"inlierFraction": float(inliers.mean()), "relativeScale": float(scale)})
                # Residual of every pixel under the rigid motion marks independently moving content
                previousAll = previous["points"]
                validPrev = np.isfinite(previousAll).all(-1)
                predicted = np.full_like(previousAll, np.nan)
                predicted[validPrev] = scale * previousAll[validPrev] @ rotation.T + translation
                uu, vv = np.meshgrid(np.arange(width), np.arange(height))
                ut = np.clip(np.round(uu + flow[..., 0]).astype(int), 0, width - 1)
                vt = np.clip(np.round(vv + flow[..., 1]).astype(int), 0, height - 1)
                observed = pointMap[vt, ut]
                residual = np.linalg.norm(observed - predicted, axis=-1)
                movingPrev = residual > 2 * config.staticThresholdRelative * medianDepth
                dynamicMask[vt[movingPrev], ut[movingPrev]] = True
                dynamicMask = cv2.morphologyEx(dynamicMask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
            # Similarity chain: X_prev = Rᵀ(X_cur − t)/s, X_world = s_w R_w X_prev + t_w
            previousFromCurrent = relative.inverse()
            previousWorld = previous["worldFromCamera"]
            worldFromCamera = CameraPose(previousWorld.rotation @ previousFromCurrent.rotation, previousWorld.translation + previous["worldScale"] / max(scale, 1e-9) * previousWorld.rotation @ previousFromCurrent.translation)
            worldScale = previous["worldScale"] / max(scale, 1e-9)
        overlay = cv2.cvtColor(colorImage, cv2.COLOR_RGB2BGR)
        overlay[dynamicMask] = (0.4 * overlay[dynamicMask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(outputDir / f"motion_mask_{index:04d}.png"), overlay)
        valid = np.isfinite(pointMap).all(-1)
        worldPoints = worldScale * pointMap[valid] @ worldFromCamera.rotation.T + worldFromCamera.translation
        labels = dynamicMask[valid]
        colors = colorImage[valid]
        staticPoints.append(worldPoints[~labels])
        staticColors.append(colors[~labels])
        sequencePositions.append(worldPoints)
        sequenceTimes.append(np.full(len(worldPoints), timestampsMs[index] / 1000.0))
        sequenceLabels.append(labels.astype(np.int32))
        sequenceColors.append(colors)
        frameBundle = GeometryBundle(worldPoints, units=Units.METER, coordinateFrame="first-camera", modelRegistry=[config.modelId])
        frameBundle.setAttribute("colors", colors)
        frameBundle.setAttribute("semanticLabel", labels.astype(np.int32))
        frameBundle.setAttribute("timestamp", np.full(len(worldPoints), timestampsMs[index] / 1000.0))
        frameBundle.fillProvenance(Provenance.MONOCULAR_ESTIMATED)
        exportPointCloud(frameBundle, outputDir / f"frame_{index:04d}.ply")
        record.update({"points": int(valid.sum()), "dynamicFraction": float(labels.mean()) if len(labels) else 0.0, "cameraCenter": worldFromCamera.translation.tolist()})
        trajectory.append({"timestampMs": timestampsMs[index], "rotation": worldFromCamera.rotation.tolist(), "center": worldFromCamera.translation.tolist()})
        perFrame.append(record)
        previous = {"gray": gray, "points": pointMap, "worldFromCamera": worldFromCamera, "worldScale": worldScale}
        if onProgress:
            onProgress(index + 1, len(frameNames))
    static, colors, counts = voxelDownsample(np.concatenate(staticPoints), np.concatenate(staticColors), config.voxelSize)
    staticBundle = GeometryBundle(static, units=Units.METER, coordinateFrame="first-camera", modelRegistry=[config.modelId])
    staticBundle.setAttribute("colors", colors)
    staticBundle.setAttribute("observationCount", counts)
    staticBundle.fillProvenance(Provenance.MONOCULAR_ESTIMATED)
    exportPointCloud(staticBundle, outputDir / "static_background.ply")
    np.savez_compressed(outputDir / "geometry_sequence.npz", positions=np.concatenate(sequencePositions).astype(np.float32), timestamps=np.concatenate(sequenceTimes), dynamicLabel=np.concatenate(sequenceLabels), colors=np.concatenate(sequenceColors), frameOffsets=np.cumsum([0] + [len(p) for p in sequencePositions]))
    summary = {"frames": perFrame, "trajectory": trajectory, "staticPoints": int(len(static)), "config": asdict(config), "units": "meter (estimated by MoGe-2, not calibrated)", "method": "per-frame monocular pointmaps + DIS flow + robust 3D similarity chaining; MonST3R not used"}
    (outputDir / "dynamic_summary.json").write_text(json.dumps(summary, indent=1))
    return {"frames": len(frameNames), "staticPoints": int(len(static)), "meanDynamicFraction": float(np.mean([f["dynamicFraction"] for f in perFrame]))}
