from __future__ import annotations

import itertools

import numpy as np

from yor.core.representation import GeometryBundle


# The 24 proper rotations that map coordinate axes onto coordinate axes: candidate conventions between two generators
def axisRotations() -> list[np.ndarray]:
    rotations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[range(3), permutation] = signs
            if np.linalg.det(matrix) > 0:
                rotations.append(matrix)
    return rotations


def samplePoints(bundle: GeometryBundle, count: int, seed: int = 0) -> np.ndarray:
    import trimesh

    points, _ = trimesh.sample.sample_surface(trimesh.Trimesh(bundle.positions, bundle.faces, process=False), count, seed=seed)
    return np.asarray(points)


# Similarity ICP (rotation, translation, uniform scale) of source points onto target points; returns a 4x4 and the final RMS
def similarityIcp(source: np.ndarray, target: np.ndarray, initial: np.ndarray, distances: list[float]) -> tuple[np.ndarray, float]:
    import open3d as o3d

    sourceCloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source))
    targetCloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    transform = initial
    result = None
    for distance in distances:
        result = o3d.pipelines.registration.registration_icp(sourceCloud, targetCloud, distance, transform, estimation, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        transform = result.transformation
    return np.asarray(transform), float(result.inlier_rmse) if result is not None else np.inf


def applyTransform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


# Symmetric mean closest-point distance between two point sets
def chamfer(first: np.ndarray, second: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    return float(cKDTree(second).query(first)[0].mean() + cKDTree(first).query(second)[0].mean()) / 2


# Bring a full-shape prior into the reference mesh's frame: try every axis convention, register with similarity ICP, keep the closest
# Each of the 24 axis rotations is tried twice: placed by the photo's outline (TripoSR's image-plane extent is reliable, its depth is not)
# and then pulled onto TripoSR by scaled ICP
def alignShapePrior(prior: GeometryBundle, reference: GeometryBundle, camera=None, mask: np.ndarray | None = None, samples: int = 20000) -> tuple[np.ndarray, dict]:
    import cv2

    priorPoints = samplePoints(prior, samples)
    referencePoints = samplePoints(reference, samples, seed=1)
    priorCentre, referenceCentre = priorPoints.mean(axis=0), referencePoints.mean(axis=0)
    referenceSize = np.linalg.norm(np.ptp(referencePoints, axis=0))
    scale = referenceSize / np.linalg.norm(np.ptp(priorPoints, axis=0))
    target = cv2.resize(mask.astype(np.uint8), (128, 128), interpolation=cv2.INTER_AREA).astype(bool) if mask is not None else None

    def silhouetteIou(points: np.ndarray) -> float:
        if target is None:
            return 1.0
        silhouette = splatSilhouette(points, camera, 128)
        return float((silhouette & target).sum() / max((silhouette | target).sum(), 1))

    initials = []
    for rotation in axisRotations():
        initial = np.eye(4)
        initial[:3, :3] = scale * rotation
        initial[:3, 3] = referenceCentre - scale * rotation @ priorCentre
        initials.append(("icp", rotation, initial))
        if camera is not None:
            right, up, _ = camera.axes()
            rotated = (priorPoints - priorCentre) @ rotation.T
            fit = np.sqrt(np.ptp(referencePoints @ up) * np.ptp(referencePoints @ right) / max(np.ptp(rotated @ up) * np.ptp(rotated @ right), 1e-12))
            placed = np.eye(4)
            placed[:3, :3] = fit * rotation
            moved = rotated * fit
            placed[:3, 3] = (referencePoints.max(0) + referencePoints.min(0)) / 2 - (moved.max(0) + moved.min(0)) / 2 - fit * rotation @ priorCentre
            initials.append(("silhouette", rotation, placed))
            initials.append(("silhouette+icp", rotation, placed))
    candidates = []
    for kind, rotation, initial in initials:
        transform = initial if kind == "silhouette" else similarityIcp(priorPoints, referencePoints, initial, [0.2 * referenceSize, 0.08 * referenceSize, 0.03 * referenceSize])[0]
        moved = applyTransform(priorPoints, transform)
        candidates.append({"kind": kind, "rotation": rotation, "transform": transform, "iou": silhouetteIou(moved), "chamfer": chamfer(moved, referencePoints) / referenceSize})
    # The silhouette refinement that follows fixes shift, scale and small rotations, so coverage only has to rule out wrong poses; among plausible poses the closest surface wins
    bestIou = max(c["iou"] for c in candidates)
    near = sorted([c for c in candidates if c["iou"] >= 0.6 * bestIou], key=lambda c: c["chamfer"])
    best = near[0]
    runnerUp = sorted(candidates, key=lambda c: c["chamfer"])[1]["chamfer"] if len(candidates) > 1 else None
    return best["transform"], {"chamferRelative": best["chamfer"], "runnerUpChamferRelative": runnerUp, "silhouetteIou": best["iou"], "initialisation": best["kind"], "axisRotation": best["rotation"].tolist(), "scale": float(np.cbrt(np.linalg.det(best["transform"][:3, :3])))}


# Silhouette of dense surface samples splatted into a side x side mask and closed; cheap enough for an optimiser loop
def splatSilhouette(points: np.ndarray, camera, side: int) -> np.ndarray:
    import cv2

    x, y, _ = camera.project(points)
    scale = side / camera.image.shape[0]
    ok = np.isfinite(x) & np.isfinite(y)
    columns, rows = (x[ok] * scale).astype(int), (y[ok] * scale).astype(int)
    inside = (columns >= 0) & (columns < side) & (rows >= 0) & (rows < side)
    canvas = np.zeros((side, side), np.uint8)
    canvas[rows[inside], columns[inside]] = 1
    return cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)


def rotationFromAngles(angles: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(angles).as_matrix()


# Refine the registered prior against the photo's own silhouette: small rotation, image-plane shift and scale about its centre.
# Depth along the view ray stays where registration put it (a silhouette barely constrains it)
def refineToSilhouette(positions: np.ndarray, faces: np.ndarray, camera, target: np.ndarray, side: int = 256) -> tuple[np.ndarray, dict]:
    import cv2
    from scipy.optimize import minimize

    target = cv2.resize(target.astype(np.uint8), (side, side), interpolation=cv2.INTER_AREA).astype(bool)
    targetDistance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5) / side
    insideDistance = cv2.distanceTransform(target.astype(np.uint8), cv2.DIST_L2, 5) / side
    import trimesh

    samples, _ = trimesh.sample.sample_surface(trimesh.Trimesh(positions, faces, process=False), 40 * side * side // 16, seed=0)
    samples = np.asarray(samples)
    centre = positions.mean(axis=0)
    right, up, _ = camera.axes()

    def place(params: np.ndarray, points: np.ndarray) -> np.ndarray:
        rotation = rotationFromAngles(params[:3])
        return centre + np.exp(params[5]) * (points - centre) @ rotation.T + params[3] * right + params[4] * up

    # Pixels drawn outside the photo mask cost their distance to it, and mask pixels left uncovered cost their depth inside it
    def cost(params: np.ndarray) -> float:
        drawn = splatSilhouette(place(params, samples), camera, side)
        return float(targetDistance[drawn].sum() + insideDistance[target & ~drawn].sum()) / max(target.sum(), 1) * side

    start = np.zeros(6)
    before = splatSilhouette(samples, camera, side)
    result = minimize(cost, start, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 1500})
    placed = place(result.x, positions)
    after = splatSilhouette(place(result.x, samples), camera, side)
    iou = lambda drawn: float((drawn & target).sum() / max((drawn | target).sum(), 1))
    return placed, {"iouBefore": iou(before), "iouAfter": iou(after), "rotationDegrees": np.degrees(result.x[:3]).round(2).tolist(), "shift": result.x[3:5].round(4).tolist(), "scale": float(np.exp(result.x[5])), "evaluations": int(result.nfev)}


# Camera-frame point grid of a ray-distance map, with normals from its local cross product (pointing back at the camera)
def distanceMapPoints(distance: np.ndarray, camera) -> tuple[np.ndarray, np.ndarray]:
    side = distance.shape[0]
    right, up, forward = camera.axes()
    focal = (side / 2) / np.tan(np.radians(camera.fovyDegrees) / 2)
    grid = (np.arange(side) + 0.5 - side / 2) / focal
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * up
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    points = camera.position + directions * distance[..., None]
    du = np.gradient(points, axis=1)
    dv = np.gradient(points, axis=0)
    normals = np.cross(dv, du)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    flip = (normals * directions).sum(-1) > 0
    normals[flip] *= -1
    return points, normals


# Prior vertices the input camera sees (first hit along their ray)
def cameraVisible(positions: np.ndarray, camera, modelDistance: np.ndarray, tolerance: float) -> np.ndarray:
    side = modelDistance.shape[0]
    x, y, _ = camera.project(positions)
    x, y = x * side / camera.image.shape[1], y * side / camera.image.shape[0]
    onImage = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < side) & (y >= 0) & (y < side)
    rows, columns = np.where(onImage, y, 0).astype(int), np.where(onImage, x, 0).astype(int)
    seenDistance = np.where(onImage, np.nan_to_num(modelDistance, nan=-1.0)[rows, columns], -1.0)
    return onImage & (np.abs(seenDistance - np.linalg.norm(positions - camera.position, axis=1)) < tolerance)


# Grey clay render from the input camera, lit from the camera; enough for a face landmarker to find the prior's face
def clayRender(positions: np.ndarray, faces: np.ndarray, camera, side: int) -> tuple[np.ndarray, np.ndarray]:
    hit, triangle, _, distance = camera.cast(positions, faces, side)
    corners = positions[faces[triangle]]
    normals = np.cross(corners[..., 1, :] - corners[..., 0, :], corners[..., 2, :] - corners[..., 0, :])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    right, up, forward = camera.axes()
    light = -forward + 0.5 * up - 0.3 * right
    shade = 0.2 + 0.8 * np.abs(normals @ (light / np.linalg.norm(light)))
    image = np.where(hit[..., None], (shade[..., None] * np.array([215, 210, 200])), 255).astype(np.uint8)
    return image, distance


# Re-pose the prior's head so its face landmarks land on the photo's: a similarity transform about the head solved by
# robust reprojection least squares, blended to nothing across the neck so the body keeps its registered pose
def articulateHead(positions: np.ndarray, camera, distance: np.ndarray, renderLandmarks: np.ndarray, photoLandmarks: np.ndarray, landmarkIds: list[int]) -> tuple[np.ndarray, dict]:
    from scipy.optimize import least_squares

    from yor.reconstruction.texture import smoothstep

    side = distance.shape[0]
    grid, _ = distanceMapPoints(np.nan_to_num(distance), camera)
    pixels = np.clip(renderLandmarks[landmarkIds].round().astype(int), 0, side - 1)
    found = np.isfinite(distance[pixels[:, 1], pixels[:, 0]])
    anchors = grid[pixels[found, 1], pixels[found, 0]]
    targets = photoLandmarks[landmarkIds][found]
    if len(anchors) < 10:
        raise ValueError("too few face landmarks land on the prior's surface")
    pivot = anchors.mean(axis=0)
    right, up, forward = camera.axes()

    def transform(params: np.ndarray, points: np.ndarray) -> np.ndarray:
        return pivot + np.exp(params[6]) * (points - pivot) @ rotationFromAngles(params[:3]).T + params[3:6]

    # Moving along the view ray and scaling trade off almost exactly in a projection, so both are held near zero
    def residual(params: np.ndarray) -> np.ndarray:
        x, y, _ = camera.project(transform(params, anchors))
        return np.concatenate([(x - targets[:, 0]) / side, (y - targets[:, 1]) / side, [0.05 * float(params[3:6] @ forward), 0.05 * params[6]]])

    before = np.abs(residual(np.zeros(7))[:-2]).reshape(2, -1)
    result = least_squares(residual, np.zeros(7), loss="soft_l1", f_scale=0.01)
    after = np.abs(result.fun[:-2]).reshape(2, -1)
    # Blend weight from height along the camera's up axis: full above the chin, none below the collar
    height = (positions - pivot) @ up
    chin = (anchors - pivot) @ up
    faceHeight = float(np.ptp(chin))
    weight = smoothstep(height, chin.min() - 0.45 * faceHeight, chin.min() + 0.05 * faceHeight)
    moved = positions + weight[:, None] * (transform(result.x, positions) - positions)
    return moved, {
        "landmarks": int(len(anchors)), "rotationDegrees": np.degrees(result.x[:3]).round(2).tolist(), "translation": result.x[3:6].round(4).tolist(), "scale": float(np.exp(result.x[6])),
        "meanErrorPxBefore": float(np.hypot(*before).mean() * side), "meanErrorPxAfter": float(np.hypot(*after).mean() * side), "side": side,
    }
