from __future__ import annotations

import numpy as np


def vertexNormals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = positions[faces]
    faceNormals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], faceNormals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def lookAt(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return right, np.cross(right, forward), forward


# Eyes on a sphere around `target`; azimuth 0 is the input camera, measured about `up`
def ringEyes(inputEye: np.ndarray, target: np.ndarray, up: np.ndarray, azimuths: list[float], elevations: list[float]) -> list[tuple[float, float, np.ndarray]]:
    from scipy.spatial.transform import Rotation

    up = up / np.linalg.norm(up)
    offset = inputEye - target
    level = offset - (offset @ up) * up
    level *= np.linalg.norm(offset) / np.linalg.norm(level)
    side = np.cross(up, level / np.linalg.norm(level))
    eyes = []
    for elevation in elevations:
        tilted = Rotation.from_rotvec(np.radians(elevation) * -side).apply(level)
        for azimuth in azimuths:
            eyes.append((azimuth, elevation, target + Rotation.from_rotvec(np.radians(azimuth) * up).apply(tilted)))
    return eyes


# Ray-cast smooth normals (world frame, facing the camera) and the hit mask of a side x side pinhole view
def renderNormals(positions: np.ndarray, faces: np.ndarray, eye: np.ndarray, target: np.ndarray, up: np.ndarray, side: int, fovyDegrees: float, smooth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(positions.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    right, cameraUp, forward = lookAt(eye, target, up)
    grid = (np.arange(side) + 0.5 - side / 2) / ((side / 2) / np.tan(np.radians(fovyDegrees) / 2))
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * cameraUp
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    hits = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(eye, directions.shape), directions], -1).astype(np.float32)))
    hit = np.isfinite(hits["t_hit"].numpy())
    ids = hits["primitive_ids"].numpy().astype(np.int64)[hit]
    uv = hits["primitive_uvs"].numpy()[hit]
    weights = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    smooth = vertexNormals(positions, faces) if smooth is None else smooth
    normals = np.einsum("nk,nkd->nd", weights, smooth[faces[ids]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals *= -np.sign((normals * directions[hit]).sum(1, keepdims=True))
    image = np.zeros((side, side, 3))
    image[hit] = normals
    return hit, image


# Angular error where both silhouettes overlap, plus silhouette IoU, for one view
def compareNormalViews(hitA: np.ndarray, normalsA: np.ndarray, hitB: np.ndarray, normalsB: np.ndarray) -> dict:
    both = hitA & hitB
    union = hitA | hitB
    angles = np.degrees(np.arccos(np.clip((normalsA[both] * normalsB[both]).sum(1), -1, 1)))
    if not both.any():
        return {"silhouetteIou": 0.0, "meanAngleDeg": float("nan"), "medianAngleDeg": float("nan"), "within20Deg": 0.0, "within30Deg": 0.0}
    return {
        "silhouetteIou": float(both.sum() / max(union.sum(), 1)),
        "meanAngleDeg": float(angles.mean()), "medianAngleDeg": float(np.median(angles)),
        "within20Deg": float((angles < 20).mean()), "within30Deg": float((angles < 30).mean()),
    }


# Similarity transform (4x4) taking `positions` onto `reference`: scaled ICP from a few rotations about the given start
def alignToReference(positions: np.ndarray, faces: np.ndarray, referencePositions: np.ndarray, referenceFaces: np.ndarray, initial: np.ndarray | None = None, samples: int = 30000) -> tuple[np.ndarray, float]:
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    from yor.evaluation.metrics import samplePoints

    source, _ = samplePoints(positions, faces, samples, seed=1)
    target, _ = samplePoints(referencePositions, referenceFaces, samples, seed=2)
    start = np.eye(4) if initial is None else initial
    moved = source @ start[:3, :3].T + start[:3, 3]
    diagonal = float(np.linalg.norm(np.ptp(referencePositions, axis=0)))
    scale = np.sqrt(((target - target.mean(0)) ** 2).sum(1).mean() / ((moved - moved.mean(0)) ** 2).sum(1).mean())
    sourceCloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
    targetCloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
    best = None
    for yaw in (-20, -10, 0, 10, 20):
        for pitch in (-15, 0, 15):
            rotation = Rotation.from_euler("zy", [yaw, pitch], degrees=True).as_matrix()
            guess = np.eye(4)
            guess[:3, :3] = scale * rotation
            guess[:3, 3] = target.mean(0) - scale * rotation @ moved.mean(0)
            result = o3d.pipelines.registration.registration_icp(sourceCloud, targetCloud, 0.05 * diagonal, guess @ start, estimation, criteria)
            if best is None or result.fitness > best.fitness or (result.fitness == best.fitness and result.inlier_rmse < best.inlier_rmse):
                best = result
    refined = o3d.pipelines.registration.registration_icp(sourceCloud, targetCloud, 0.02 * diagonal, best.transformation, estimation, criteria)
    return np.asarray(refined.transformation), float(refined.fitness)


# Normal error and silhouette IoU of an aligned prediction against the reference from every ring view
def ringNormalErrors(positions: np.ndarray, faces: np.ndarray, referencePositions: np.ndarray, referenceFaces: np.ndarray, inputEye: np.ndarray, target: np.ndarray, up: np.ndarray,
                     azimuths: list[float], elevations: list[float], side: int = 384, fovyDegrees: float = 40.0) -> list[dict]:
    smooth, referenceSmooth = vertexNormals(positions, faces), vertexNormals(referencePositions, referenceFaces)
    rows = []
    for azimuth, elevation, eye in ringEyes(inputEye, target, up, azimuths, elevations):
        hit, normals = renderNormals(positions, faces, eye, target, up, side, fovyDegrees, smooth)
        referenceHit, referenceNormals = renderNormals(referencePositions, referenceFaces, eye, target, up, side, fovyDegrees, referenceSmooth)
        rows.append({"azimuthDeg": azimuth, "elevationDeg": elevation, **compareNormalViews(hit, normals, referenceHit, referenceNormals)})
    return rows
