from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from yor.core.cameras import CameraPose, Intrinsics, projectPoints
from yor.core.representation import GeometryBundle
from yor.fusion.tsdf import TsdfConfig, TsdfVolume
from yor.reconstruction.sfm import SfmResult


@dataclass
class DenseConfig:
    workingWidth: int = 960
    minTriangulationDeg: float = 4.0
    maxViewAngleDeg: float = 35.0
    neighbours: int = 2
    blockSize: int = 5
    uniquenessRatio: int = 10
    leftRightTolerance: float = 1.5
    voxelCount: int = 256
    truncationVoxels: float = 4.0
    memoryBudgetBytes: int = 2 * 1024**3
    sparseAgreementTolerance: float = 0.05
    maxDisparities: int = 512
    preferredTriangulationDeg: float = 8.0
    minFusedWeight: float = 0.3


def distortionFor(sfmCameraParams: list[float] | None) -> np.ndarray:
    coefficients = np.zeros(5)
    if sfmCameraParams is not None and len(sfmCameraParams) >= 4:
        coefficients[0] = sfmCameraParams[3]
    return coefficients


def loadUndistorted(imagePath: Path, intrinsics: Intrinsics, distortion: np.ndarray, workingWidth: int) -> tuple[np.ndarray, Intrinsics]:
    image = cv2.imread(str(imagePath), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(imagePath)
    if image.shape[1] != intrinsics.width:
        image = cv2.resize(image, (intrinsics.width, intrinsics.height), interpolation=cv2.INTER_AREA)
    undistorted = cv2.undistort(image, intrinsics.matrix, distortion)
    factor = workingWidth / intrinsics.width
    if factor < 1:
        undistorted = cv2.resize(undistorted, (round(intrinsics.width * factor), round(intrinsics.height * factor)), interpolation=cv2.INTER_AREA)
        return undistorted, intrinsics.scaled(factor)
    return undistorted, intrinsics


# Neighbours with enough baseline for triangulation but similar viewing direction for matching
def selectStereoPairs(result: SfmResult, config: DenseConfig) -> dict[str, list[str]]:
    names = list(result.images)
    centers = np.array([result.images[n].pose.center for n in names])
    forwards = np.array([result.images[n].pose.rotation[2] for n in names])
    sceneCenter = np.median(result.points.positions, axis=0) if result.points.count else centers.mean(axis=0)
    pairs: dict[str, list[str]] = {}
    for i, name in enumerate(names):
        candidates = []
        for j in range(len(names)):
            if i == j:
                continue
            viewAngle = np.degrees(np.arccos(np.clip(forwards[i] @ forwards[j], -1, 1)))
            rayA, rayB = sceneCenter - centers[i], sceneCenter - centers[j]
            triangulation = np.degrees(np.arccos(np.clip(rayA @ rayB / (np.linalg.norm(rayA) * np.linalg.norm(rayB) + 1e-12), -1, 1)))
            if viewAngle <= config.maxViewAngleDeg and triangulation >= config.minTriangulationDeg:
                # Prefer ~15° triangulation angle
                candidates.append((abs(triangulation - config.preferredTriangulationDeg), names[j]))
        pairs[name] = [n for _, n in sorted(candidates)[: config.neighbours]]
    return pairs


# Rectified SGBM between reference and source; returns depth in the reference (undistorted, working-scale) camera
def pairDepth(reference: np.ndarray, source: np.ndarray, intrinsicsRef: Intrinsics, intrinsicsSrc: Intrinsics, poseRef: CameraPose, poseSrc: CameraPose, config: DenseConfig, depthRange: tuple[float, float]) -> np.ndarray:
    relativeRotation = poseSrc.rotation @ poseRef.rotation.T
    relativeTranslation = poseSrc.translation - relativeRotation @ poseRef.translation
    size = (reference.shape[1], reference.shape[0])
    rect1, rect2, proj1, proj2, q, _, _ = cv2.stereoRectify(intrinsicsRef.matrix, np.zeros(5), intrinsicsSrc.matrix, np.zeros(5), size, relativeRotation, relativeTranslation.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1 = cv2.initUndistortRectifyMap(intrinsicsRef.matrix, np.zeros(5), rect1, proj1, size, cv2.CV_32FC1)
    map2 = cv2.initUndistortRectifyMap(intrinsicsSrc.matrix, np.zeros(5), rect2, proj2, size, cv2.CV_32FC1)
    left = cv2.cvtColor(cv2.remap(reference, *map1, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(cv2.remap(source, *map2, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    # Source centre in the rectified reference frame decides the epipolar axis and disparity sign
    sourceCenter = rect1 @ (poseRef.rotation @ poseSrc.center + poseRef.translation)
    vertical = abs(sourceCenter[1]) > abs(sourceCenter[0])
    baselineLength = float(abs(sourceCenter[1] if vertical else sourceCenter[0]))
    if vertical:
        left, right = cv2.rotate(left, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(right, cv2.ROTATE_90_CLOCKWISE)
    # SGBM needs the source to the right of the reference; after a clockwise rotation new x = −y
    flip = sourceCenter[1] > 0 if vertical else sourceCenter[0] < 0
    if flip:
        left, right = cv2.flip(left, 1), cv2.flip(right, 1)
    # Disparity search range from the sparse SfM depth range: d = f�B / Z
    focal = proj1[0, 0]
    minDisparity = max(0, int(np.floor(focal * baselineLength / (depthRange[1] * 1.3))))
    maxDisparity = int(np.ceil(focal * baselineLength / (depthRange[0] * 0.7)))
    numDisparities = int(min(config.maxDisparities, np.ceil(max(16, maxDisparity - minDisparity) / 16) * 16))
    widthLimit = (left.shape[1] - minDisparity - config.blockSize) // 16 * 16
    if widthLimit < 16:
        return np.zeros(reference.shape[:2], np.float32)
    numDisparities = min(numDisparities, widthLimit)
    matcher = cv2.StereoSGBM_create(minDisparity=minDisparity, numDisparities=numDisparities, blockSize=config.blockSize, P1=8 * config.blockSize**2, P2=32 * config.blockSize**2, uniquenessRatio=config.uniquenessRatio, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(left, right).astype(np.float32) / 16.0
    rightMatcher = cv2.ximgproc.createRightMatcher(matcher) if hasattr(cv2, "ximgproc") else None
    if rightMatcher is None:
        # Left-right check by matching flipped images
        flippedDisparity = matcher.compute(cv2.flip(right, 1), cv2.flip(left, 1)).astype(np.float32) / 16.0
        rightDisparity = cv2.flip(flippedDisparity, 1)
        columns = np.arange(disparity.shape[1])[None, :].repeat(disparity.shape[0], 0)
        target = np.clip(np.round(columns - disparity).astype(int), 0, disparity.shape[1] - 1)
        backDisparity = np.take_along_axis(rightDisparity, target, axis=1)
        disparity[np.abs(disparity - backDisparity) > config.leftRightTolerance] = -1
    if flip:
        disparity = cv2.flip(disparity, 1)
    if vertical:
        disparity = cv2.rotate(disparity, cv2.ROTATE_90_COUNTERCLOCKWISE)
    valid = disparity > max(0.5, minDisparity)
    principalX, principalY = proj1[0, 2], proj1[1, 2]
    rows, columns = np.nonzero(valid)
    z = focal * baselineLength / disparity[valid]
    pointsRect = np.stack([(columns - principalX) * z / focal, (rows - principalY) * z / focal, z], axis=1)
    pointsCamera = pointsRect @ rect1
    identity = CameraPose(np.eye(3), np.zeros(3))
    pixels, depth = projectPoints(intrinsicsRef, identity, pointsCamera)
    depthImage = np.full(reference.shape[:2], np.inf, np.float32)
    u, v = np.round(pixels[:, 0]).astype(int), np.round(pixels[:, 1]).astype(int)
    inside = (depth > 0) & (u >= 0) & (u < depthImage.shape[1]) & (v >= 0) & (v < depthImage.shape[0])
    np.minimum.at(depthImage, (v[inside], u[inside]), depth[inside].astype(np.float32))
    depthImage[~np.isfinite(depthImage)] = 0
    return depthImage


# Pixels are kept only where depths from different source views agree; agreement count becomes the fusion weight
def consistentDepth(depths: list[np.ndarray], tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(depths)
    valid = stack > 0
    median = np.where(valid.any(0), np.nanmedian(np.where(valid, stack, np.nan), axis=0), 0)
    agree = valid & (np.abs(stack - median) <= tolerance * np.maximum(median, 1e-9))
    count = agree.sum(0)
    fused = np.where(count > 0, np.where(agree, stack, 0).sum(0) / np.maximum(count, 1), 0)
    # Reject pixels where several views measured depth but no two agreed
    conflicting = (valid.sum(0) >= 2) & (count < 2)
    fused[conflicting] = 0
    count[conflicting] = 0
    return fused.astype(np.float32), count


def sparseDepthCheck(depth: np.ndarray, intrinsics: Intrinsics, pose: CameraPose, sparsePoints: np.ndarray) -> float:
    pixels, z = projectPoints(intrinsics, pose, sparsePoints)
    u, v = np.round(pixels[:, 0]).astype(int), np.round(pixels[:, 1]).astype(int)
    inside = (z > 0) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    dense = depth[v[inside], u[inside]]
    usable = dense > 0
    if usable.sum() < 10:
        return float("nan")
    return float(np.median(np.abs(dense[usable] - z[inside][usable]) / z[inside][usable]))


def denseReconstruct(result: SfmResult, imageDir: Path, outputDir: Path, config: DenseConfig, distortionParams: dict[str, list[float]] | None = None, pixelWeightFn: Callable[[str, tuple[int, int]], np.ndarray | None] | None = None, onProgress: Callable[[int, int], None] | None = None) -> tuple[GeometryBundle, dict]:
    outputDir = Path(outputDir)
    depthDir = outputDir / "depth"
    depthDir.mkdir(parents=True, exist_ok=True)
    pairs = selectStereoPairs(result, config)
    sparse = result.points.positions.astype(np.float64)
    lower, upper = np.percentile(sparse, 2, axis=0), np.percentile(sparse, 98, axis=0)
    padding = 0.1 * (upper - lower)
    lower, upper = lower - padding, upper + padding
    voxelSize = float((upper - lower).max() / config.voxelCount)
    tsdf = TsdfVolume(TsdfConfig.fromBounds(lower, upper, voxelSize, config.truncationVoxels, config.memoryBudgetBytes))
    stats = {"views": {}, "voxelSize": tsdf.config.voxelSize, "dimensions": list(tsdf.config.dimensions)}
    cache: dict[str, tuple[np.ndarray, Intrinsics]] = {}

    def loadView(name: str) -> tuple[np.ndarray, Intrinsics]:
        if name not in cache:
            registered = result.images[name]
            cache[name] = loadUndistorted(Path(imageDir) / name, registered.intrinsics, distortionFor((distortionParams or {}).get(name)), config.workingWidth)
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
        return cache[name]

    names = list(result.images)
    for index, name in enumerate(names):
        if not pairs[name]:
            stats["views"][name] = {"skipped": "no suitable stereo neighbour"}
            continue
        reference, intrinsics = loadView(name)
        pose = result.images[name].pose
        _, sparseDepth = projectPoints(intrinsics, pose, sparse)
        sparseDepth = sparseDepth[sparseDepth > 0]
        depthRange = (float(np.percentile(sparseDepth, 1)), float(np.percentile(sparseDepth, 99)))
        depths = []
        for neighbour in pairs[name]:
            source, intrinsicsSource = loadView(neighbour)
            depths.append(pairDepth(reference, source, intrinsics, intrinsicsSource, result.images[name].pose, result.images[neighbour].pose, config, depthRange))
        depth, agreement = consistentDepth(depths, config.sparseAgreementTolerance)
        sparseError = sparseDepthCheck(depth, intrinsics, result.images[name].pose, sparse)
        weights = agreement.astype(np.float32)
        if pixelWeightFn is not None:
            extra = pixelWeightFn(name, depth.shape)
            if extra is not None:
                weights *= extra
        if not (depth > 0).any():
            stats["views"][name] = {"neighbours": pairs[name], "validPixels": 0, "skipped": "no consistent stereo depth"}
            continue
        np.savez_compressed(depthDir / f"{Path(name).stem}.npz", depth=depth, weight=weights)
        integrated = tsdf.integrate(depth, intrinsics, result.images[name].pose, weights, cv2.cvtColor(reference, cv2.COLOR_BGR2RGB), channel="measured")
        stats["views"][name] = {"neighbours": pairs[name], "validPixels": int((depth > 0).sum()), "sparseRelativeDepthError": sparseError, "voxelsUpdated": integrated}
        if onProgress:
            onProgress(index + 1, len(names))
    usable = [v for v in stats["views"].values() if v.get("validPixels")]
    if not usable:
        raise ValueError("dense stereo produced no consistent depth in any view; images may lack overlap or texture, or the baseline is too small/large")
    mesh = tsdf.extractMesh(minWeight=config.minFusedWeight)
    mesh.coordinateFrame = "sfm"
    mesh.modelRegistry = ["colmap", "opencv-sgbm", "yor-tsdf"]
    (outputDir / "dense_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    return mesh, stats


# OpenMVS densification via its CLI when installed (DensifyPointCloud, ReconstructMesh, TextureMesh)
def openMvsAvailable() -> bool:
    return all(shutil.which(b) for b in ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh"))


def runOpenMvs(colmapUndistortedDir: Path, workDir: Path, texture: bool = True) -> Path:
    if not openMvsAvailable():
        raise FileNotFoundError("OpenMVS binaries (InterfaceCOLMAP, DensifyPointCloud, ReconstructMesh) are not on PATH")
    workDir.mkdir(parents=True, exist_ok=True)
    scene = workDir / "scene.mvs"
    steps = [
        ["InterfaceCOLMAP", "-i", str(colmapUndistortedDir), "-o", str(scene)],
        ["DensifyPointCloud", str(scene), "-w", str(workDir)],
        ["ReconstructMesh", str(workDir / "scene_dense.mvs"), "-w", str(workDir)],
    ]
    if texture:
        steps.append(["TextureMesh", str(workDir / "scene_dense.mvs"), "-m", str(workDir / "scene_dense_mesh.ply"), "-w", str(workDir), "--export-type", "obj"])
    for command in steps:
        subprocess.run(command, check=True, cwd=workDir, timeout=6 * 3600)
    return workDir / ("scene_dense_texture.obj" if texture else "scene_dense_mesh.ply")
