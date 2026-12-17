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
def alignShapePrior(prior: GeometryBundle, reference: GeometryBundle, samples: int = 20000) -> tuple[np.ndarray, dict]:
    priorPoints = samplePoints(prior, samples)
    referencePoints = samplePoints(reference, samples, seed=1)
    priorCentre, referenceCentre = priorPoints.mean(axis=0), referencePoints.mean(axis=0)
    priorSize = np.linalg.norm(np.ptp(priorPoints, axis=0))
    referenceSize = np.linalg.norm(np.ptp(referencePoints, axis=0))
    scale = referenceSize / priorSize
    candidates = []
    for rotation in axisRotations():
        initial = np.eye(4)
        initial[:3, :3] = scale * rotation
        initial[:3, 3] = referenceCentre - scale * rotation @ priorCentre
        transform, _ = similarityIcp(priorPoints, referencePoints, initial, [0.2 * referenceSize, 0.08 * referenceSize, 0.03 * referenceSize])
        candidates.append((chamfer(applyTransform(priorPoints, transform), referencePoints) / referenceSize, transform, rotation))
    candidates.sort(key=lambda item: item[0])
    best, transform, rotation = candidates[0]
    return transform, {"chamferRelative": best, "runnerUpChamferRelative": candidates[1][0], "axisRotation": rotation.tolist(), "scale": float(np.cbrt(np.linalg.det(transform[:3, :3])))}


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


def graphLaplacian(faces: np.ndarray, count: int):
    import scipy.sparse as sparse

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64)
    return (sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency).tocsr()


# Non-rigid ICP: vertices the camera sees are pulled to their closest photo-surface points, a membrane term spreads the
# displacement over the whole shape, and stiffness drops round by round so the pose is fixed before the detail
def nonRigidConform(positions: np.ndarray, faces: np.ndarray, observed: np.ndarray, observedNormals: np.ndarray, constrained: np.ndarray, maxDistance: float, stiffness: tuple[float, ...] = (30.0, 10.0, 3.0, 1.0)) -> tuple[np.ndarray, dict]:
    import scipy.sparse as sparse
    import trimesh
    from scipy.sparse.linalg import cg
    from scipy.spatial import cKDTree

    tree = cKDTree(observed)
    laplacian = graphLaplacian(faces, len(positions))
    current = positions.copy()
    history = []
    for weight in stiffness:
        normals = np.asarray(trimesh.Trimesh(current, faces, process=False).vertex_normals)
        distance, nearest = tree.query(current, distance_upper_bound=maxDistance)
        found = np.isfinite(distance) & constrained
        agree = np.zeros(len(current), bool)
        agree[found] = (normals[found] * observedNormals[nearest[found]]).sum(1) > 0.3
        dataWeight = agree.astype(np.float64)
        wanted = np.zeros_like(current)
        wanted[agree] = observed[nearest[agree]] - current[agree]
        system = (sparse.diags(dataWeight) + weight * laplacian + sparse.identity(len(current)) * 1e-8).tocsr()
        preconditioner = sparse.diags(1.0 / system.diagonal())
        displacement = np.zeros_like(current)
        for axis in range(3):
            displacement[:, axis], _ = cg(system, dataWeight * wanted[:, axis], M=preconditioner, maxiter=2000, rtol=1e-6)
        current = current + displacement
        history.append({"stiffness": weight, "matched": int(agree.sum()), "meanMatchDistance": float(distance[agree].mean()) if agree.any() else None})
    return current, {"rounds": history}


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


# The photo's monocular depth registered to the prior along the input camera's rays (robust affine in ray distance),
# as an oriented point set; pixels at depth jumps (hair against background, glasses rims) are left out
def photoSurface(prior: GeometryBundle, camera, photoDistance: np.ndarray, foreground: np.ndarray, edgeErosion: float = 0.012) -> dict:
    import cv2

    from yor.reconstruction.relief import robustAffine

    side = photoDistance.shape[0]
    hit, _, _, modelDistance = camera.cast(prior.positions, prior.faces, side)
    erosion = max(1, int(edgeErosion * side))
    region = cv2.erode(foreground.astype(np.uint8), np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8)).astype(bool)
    valid = region & hit & np.isfinite(photoDistance)
    if valid.sum() < 1000:
        raise ValueError("too few pixels where both the photo depth and the prior are defined")
    a, b, inliers = robustAffine(photoDistance[valid], modelDistance[valid])
    if a <= 0:
        raise ValueError("photo depth runs opposite to the prior's depth")
    aligned = np.where(region & np.isfinite(photoDistance), a * np.nan_to_num(photoDistance) + b, np.nan)
    framePoints, frameNormals = distanceMapPoints(np.nan_to_num(aligned), camera)
    diagonal = float(np.linalg.norm(np.ptp(prior.positions, axis=0)))
    filled = np.nan_to_num(aligned)
    jump = (np.abs(np.diff(filled, axis=0, prepend=filled[:1])) > 0.01 * diagonal) | (np.abs(np.diff(filled, axis=1, prepend=filled[:, :1])) > 0.01 * diagonal)
    jump = cv2.dilate(jump.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    front = np.isfinite(aligned) & ~jump
    pairs = front[:, 1:] & front[:, :-1]
    spacing = float(np.median(np.linalg.norm(framePoints[:, 1:] - framePoints[:, :-1], axis=-1)[pairs]))
    return {"points": framePoints[front], "normals": frameNormals[front], "aligned": aligned, "modelDistance": modelDistance, "spacing": spacing, "diagonal": diagonal, "stats": {"photoScale": a, "photoOffset": b, "inlierFraction": float(inliers.mean()), "frontPoints": int(front.sum())}}


# Prior vertices the input camera sees (first hit along their ray)
def cameraVisible(positions: np.ndarray, camera, modelDistance: np.ndarray, tolerance: float) -> np.ndarray:
    side = modelDistance.shape[0]
    x, y, _ = camera.project(positions)
    x, y = x * side / camera.image.shape[1], y * side / camera.image.shape[0]
    onImage = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < side) & (y >= 0) & (y < side)
    rows, columns = np.where(onImage, y, 0).astype(int), np.where(onImage, x, 0).astype(int)
    seenDistance = np.where(onImage, np.nan_to_num(modelDistance, nan=-1.0)[rows, columns], -1.0)
    return onImage & (np.abs(seenDistance - np.linalg.norm(positions - camera.position, axis=1)) < tolerance)


# Bend the whole prior so what the camera sees lies on the photo surface; the unseen rest follows smoothly
def conformPriorToPhoto(prior: GeometryBundle, camera, surface: dict, stiffness: tuple[float, ...] = (30.0, 10.0, 3.0, 1.0)) -> tuple[GeometryBundle, dict]:
    from yor.core.representation import Provenance

    diagonal = surface["diagonal"]
    seen = cameraVisible(prior.positions, camera, surface["modelDistance"], 0.01 * diagonal)
    conformed, stats = nonRigidConform(prior.positions, prior.faces, surface["points"], surface["normals"], seen, 0.08 * diagonal, stiffness)
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(surface["points"]).query(conformed)
    onPhoto = seen & (distance < 3 * surface["spacing"])
    result = GeometryBundle(conformed, prior.faces, coordinateFrame=prior.coordinateFrame, units=prior.units, modelRegistry=list(prior.modelRegistry), metadata=dict(prior.metadata))
    # Only surface that ended on the photo's depth counts as monocular evidence; everything else is the generator's
    result.setAttribute("provenance", np.where(onPhoto, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.GENERATIVE)).astype(np.uint8))
    result.setAttribute("confidence", np.where(onPhoto, 0.5, 0.15))
    result.setAttribute("uncertainty", np.where(onPhoto, 0.3, 1.0))
    return result, {**stats, "onPhotoFraction": float(onPhoto.mean())}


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
