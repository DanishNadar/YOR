from __future__ import annotations

import cv2
import numpy as np

from yor.core.representation import GeometryBundle, Provenance
from yor.reconstruction.texture import PhotoCamera, sampleImage, smoothstep


# Weakest evidence first: a new vertex between two labels takes the weaker one
evidenceOrder = [Provenance.GENERATIVE, Provenance.REPAIR_GENERATED, Provenance.EXTRAPOLATED, Provenance.INTERPOLATED, Provenance.MONOCULAR_ESTIMATED, Provenance.MULTIVIEW_ESTIMATED, Provenance.TRIANGULATED, Provenance.FIDUCIAL_CONSTRAINED]
evidenceRank = np.zeros(256, np.int64)
for rank, label in enumerate(evidenceOrder):
    evidenceRank[int(label)] = rank


# Midpoint (1-to-4) subdivision; float attributes are averaged and a new vertex takes the weaker provenance of its two parents
def subdivideMidpoint(bundle: GeometryBundle) -> GeometryBundle:
    faces = bundle.faces
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    middle = len(bundle.positions) + inverse.reshape(3, -1).T
    a, b, c = faces.T
    ab, bc, ca = middle.T
    newFaces = np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3)
    result = GeometryBundle(np.vstack([bundle.positions, bundle.positions[unique].mean(1)]), newFaces, coordinateFrame=bundle.coordinateFrame, units=bundle.units, metricCalibrated=bundle.metricCalibrated, scaleSource=bundle.scaleSource, modelRegistry=list(bundle.modelRegistry), metadata=dict(bundle.metadata))
    for name, values in bundle.attributes.items():
        if name == "provenance":
            first, second = values[unique[:, 0]], values[unique[:, 1]]
            middleValues = np.where(evidenceRank[first] <= evidenceRank[second], first, second)
        elif name == "normals":
            continue
        else:
            middleValues = values[unique].astype(np.float64).mean(1).astype(values.dtype)
        result.setAttribute(name, np.concatenate([values, middleValues]))
    return result


# Gaussian blur that ignores invalid pixels (normalised convolution)
def maskedBlur(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    weights = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    blurred = cv2.GaussianBlur(np.where(valid, values, 0).astype(np.float32), (0, 0), sigma)
    return blurred / np.maximum(weights, 1e-6)


# Robust affine fit target ≈ a * source + b with iterative MAD rejection
def robustAffine(source: np.ndarray, target: np.ndarray, rounds: int = 4) -> tuple[float, float, np.ndarray]:
    keep = np.ones(len(source), bool)
    a, b = 1.0, 0.0
    for _ in range(rounds):
        design = np.stack([source[keep], np.ones(int(keep.sum()))], axis=1)
        (a, b), *_ = np.linalg.lstsq(design, target[keep], rcond=None)
        residual = target - (a * source + b)
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        keep = np.abs(residual) < 3 * max(spread, 1e-9)
    return float(a), float(b), keep


# Monocular depth of the original photo resampled onto the prepared (TripoSR) pixel grid at side x side
def resampleToPrepared(distance: np.ndarray, originalSize: tuple[int, int], frame: dict, side: int, nativeSigma: float = 3.0) -> np.ndarray:
    # Blur in the depth map's own pixels: its ~12 px patch-grid ripple would otherwise show as a waffle pattern in shading
    valid = np.isfinite(distance)
    if nativeSigma > 0:
        distance = np.where(valid, maskedBlur(np.nan_to_num(distance), valid, nativeSigma), np.nan)
    preparedSide = frame["size"][0]
    centres = (np.arange(side) + 0.5) * preparedSide / side
    originalX = centres[None, :] + frame["offsetX"]
    originalY = centres[:, None] + frame["offsetY"]
    scaleX, scaleY = distance.shape[1] / originalSize[0], distance.shape[0] / originalSize[1]
    mapX = np.broadcast_to(originalX * scaleX - 0.5, (side, side)).astype(np.float32)
    mapY = np.broadcast_to(originalY * scaleY - 0.5, (side, side)).astype(np.float32)
    return cv2.remap(distance.astype(np.float32), mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


# Frequency-split relief (model shape below the band, photo depth above it); returns ray-distance change, weight and fit stats
def reliefField(modelDistance: np.ndarray, photoDistance: np.ndarray, foreground: np.ndarray, bandFraction: float, featherFraction: float = 0.02) -> tuple[np.ndarray, np.ndarray, dict]:
    side = modelDistance.shape[0]
    erosion = max(1, int(0.008 * side))
    region = cv2.erode(foreground.astype(np.uint8), np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8)).astype(bool)
    valid = region & np.isfinite(modelDistance) & np.isfinite(photoDistance)
    if valid.sum() < 500:
        return np.zeros_like(modelDistance), np.zeros_like(modelDistance), {"applied": False, "reason": "too few pixels with both depths"}
    a, b, inliers = robustAffine(photoDistance[valid], modelDistance[valid])
    if a <= 0:
        return np.zeros_like(modelDistance), np.zeros_like(modelDistance), {"applied": False, "reason": "photo depth runs opposite to model depth"}
    aligned = np.where(valid, a * np.nan_to_num(photoDistance) + b, 0)
    sigma = max(1.0, bandFraction * side)
    photoDetail = aligned - maskedBlur(aligned, valid, sigma)
    modelBase = maskedBlur(np.nan_to_num(modelDistance), valid, sigma)
    # Depth jumps (hair, occluding edges) are not relief: soft-limit them and fade the weight smoothly so no crease forms
    spread = 1.4826 * np.median(np.abs(photoDetail[valid])) + 1e-9
    limit = 6 * spread
    photoDetail = limit * np.tanh(photoDetail / limit)
    jumpFade = 1 - smoothstep(np.abs(photoDetail) / limit, 0.7, 0.95)
    jumpFade = cv2.GaussianBlur(cv2.erode(jumpFade.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), max(1.0, 0.002 * side))
    change = np.where(valid, modelBase + photoDetail - np.nan_to_num(modelDistance), 0)
    feather = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5) / max(1.0, featherFraction * side)
    weight = np.clip(feather, 0, 1) * valid * jumpFade
    residual = modelDistance[valid] - aligned[valid]
    stats = {
        "applied": True, "scale": a, "offset": b, "inlierFraction": float(inliers.mean()), "bandPixels": sigma, "pixels": int(valid.sum()),
        "detailRms": float(np.sqrt((photoDetail[valid] ** 2).mean())), "modelHighFrequencyRms": float(np.sqrt(((np.nan_to_num(modelDistance) - modelBase)[valid] ** 2).mean())),
        "lowFrequencyResidualRms": float(np.sqrt((residual[inliers] ** 2).mean())),
    }
    return change.astype(np.float32), weight.astype(np.float32), stats


# Moves vertices the camera sees along their camera rays to the relief depth; returns new positions and each vertex's distance ratio
def displaceAlongRays(positions: np.ndarray, faces: np.ndarray, camera: PhotoCamera, change: np.ndarray, weight: np.ndarray, modelDistance: np.ndarray, strength: float, maxChange: float, normalSmoothing: int = 12) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    side = change.shape[0]
    view = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), camera.position, camera.up, camera.fovyDegrees)
    x, y, _ = view.project(positions)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(ok, x, -1), np.where(ok, y, -1)
    distance = np.linalg.norm(positions - camera.position, axis=1)
    frontDistance = sampleImage(np.nan_to_num(modelDistance, nan=-1.0), x, y).reshape(-1)
    visible = ok & (np.abs(frontDistance - distance) < 0.004 * distance)
    # Facing uses smoothed normals: terrace risers have sideways normals and would otherwise stay put as stripes
    mesh = trimesh.Trimesh(positions, faces, process=False)
    averaging = trimesh.smoothing.laplacian_calculation(mesh)
    normals = np.asarray(mesh.vertex_normals)
    for _ in range(normalSmoothing):
        normals = averaging @ normals
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    toCamera = (camera.position - positions) / distance[:, None]
    facing = smoothstep((normals * toCamera).sum(1), 0.15, 0.45)
    vertexWeight = sampleImage(weight, x, y).reshape(-1) * facing * visible
    # Sample the smooth target depth and subtract the vertex's own distance; sampling the change field keeps terrace steps
    target = sampleImage(change + np.nan_to_num(modelDistance), x, y).reshape(-1)
    delta = np.clip(target - distance, -maxChange, maxChange) * strength * vertexWeight
    ratio = (distance + delta) / distance
    return camera.position + (positions - camera.position) * ratio[:, None], ratio


# Taubin smoothing only where the photo saw nothing, feathered across the seen/unseen border so no crease forms
def smoothUnseen(bundle: GeometryBundle, iterations: int, featherSteps: int = 8) -> GeometryBundle:
    import trimesh

    provenance = bundle.get("provenance")
    if provenance is None or iterations <= 0:
        return bundle
    mesh = trimesh.Trimesh(bundle.positions.copy(), bundle.faces, process=False)
    averaging = trimesh.smoothing.laplacian_calculation(mesh)
    weight = (evidenceRank[provenance] < evidenceRank[int(Provenance.MONOCULAR_ESTIMATED)]).astype(np.float64)
    for _ in range(featherSteps):
        weight = averaging @ weight
    trimesh.smoothing.filter_taubin(mesh, iterations=iterations, laplacian_operator=averaging)
    attributes = {k: v for k, v in bundle.attributes.items() if k != "normals"}
    result = GeometryBundle(bundle.positions + weight[:, None] * (np.asarray(mesh.vertices) - bundle.positions), bundle.faces, attributes, bundle.coordinateFrame, bundle.units, bundle.metricCalibrated, bundle.scaleSource, list(bundle.modelRegistry), dict(bundle.metadata))
    return result
