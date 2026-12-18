from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yor.core.representation import Provenance


@dataclass
class BakedTexture:
    vertexMap: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    image: np.ndarray
    photoFraction: float
    toneGain: list[float]
    toneOffset: list[float]


@dataclass
class PhotoCamera:
    image: np.ndarray
    mask: np.ndarray
    position: np.ndarray
    up: np.ndarray
    fovyDegrees: float

    # Right, up and forward axes of a camera at `position` looking at the origin
    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        forward = -self.position / np.linalg.norm(self.position)
        right = np.cross(forward, self.up)
        right /= np.linalg.norm(right)
        return right, np.cross(right, forward), forward

    # Pixel coordinates and depth of points seen by a pinhole camera looking at the origin
    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        right, up, forward = self.axes()
        height, width = self.image.shape[:2]
        focal = (height / 2) / np.tan(np.radians(self.fovyDegrees) / 2)
        relative = points - self.position
        depth = relative @ forward
        safe = np.where(depth > 1e-6, depth, np.nan)
        return width / 2 + focal * (relative @ right) / safe, height / 2 - focal * (relative @ up) / safe, depth

    # Ray-cast a side x side view (Open3D, CPU): hit mask, triangle id, barycentrics and ray distance per pixel
    def cast(self, positions: np.ndarray, faces: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import open3d as o3d

        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(positions.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
        right, up, forward = self.axes()
        focal = (side / 2) / np.tan(np.radians(self.fovyDegrees) / 2)
        grid = (np.arange(side) + 0.5 - side / 2) / focal
        gx, gy = np.meshgrid(grid, grid)
        directions = forward + gx[..., None] * right - gy[..., None] * up
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        rays = np.concatenate([np.broadcast_to(self.position, directions.shape), directions], axis=-1).astype(np.float32)
        hits = scene.cast_rays(o3d.core.Tensor(rays))
        distance = hits["t_hit"].numpy()
        hit = np.isfinite(distance)
        uv = hits["primitive_uvs"].numpy()
        weights = np.stack([1 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], axis=-1)
        return hit, np.where(hit, hits["primitive_ids"].numpy().astype(np.int64), 0), weights, np.where(hit, distance, np.nan)


# A synthesised image of the surface from a virtual camera, with its ray distances for the visibility test
@dataclass
class SynthesizedView:
    camera: PhotoCamera
    distance: np.ndarray


# Texels of an atlas with their surface points; the atlas is the expensive part, so it is computed once and re-shaded
@dataclass
class TexelSet:
    vertexMap: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    size: int
    rows: np.ndarray
    columns: np.ndarray
    texelFaces: np.ndarray
    weights: np.ndarray
    corners: np.ndarray
    points: np.ndarray
    normals: np.ndarray


def atlas(positions: np.ndarray, faces: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import xatlas

    chart = xatlas.Atlas()
    chart.add_mesh(positions.astype(np.float32), faces.astype(np.uint32))
    # One chart-growing pass and a higher cost cap halve the time on noisy marching-cubes meshes (about 3,900 charts at 110k faces)
    charting = xatlas.ChartOptions()
    charting.max_iterations = 0
    charting.max_cost = 8.0
    packing = xatlas.PackOptions()
    packing.resolution = size
    packing.padding = 2
    packing.blockAlign = True
    chart.generate(charting, packing)
    if chart.atlas_count != 1:
        raise RuntimeError(f"UV atlas needed {chart.atlas_count} pages at {size}px")
    vertexMap, newFaces, uvs = chart[0]
    return vertexMap.astype(np.int64), newFaces.astype(np.int64), uvs.astype(np.float64)


# Face index per texel (-1 where no chart covers it); rows follow trimesh's UV convention, v = 0 at the bottom
def rasterizeFaces(uvs: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    faceIds = np.full((size, size), -1, np.int32)
    shift = 4
    pixels = np.stack([uvs[:, 0] * size - 0.5, (1 - uvs[:, 1]) * size - 0.5], axis=1)
    fixed = np.round(pixels * (1 << shift)).astype(np.int32)
    for index, triangle in enumerate(faces):
        cv2.fillConvexPoly(faceIds, fixed[triangle], index, lineType=cv2.LINE_8, shift=shift)
    return faceIds


def barycentric(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denominator = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-20, d00 * d11 - d01 * d01, 1e-20)
    w1 = (d11 * d20 - d01 * d21) / denominator
    w2 = (d00 * d21 - d01 * d20) / denominator
    weights = np.clip(np.stack([1 - w1 - w2, w1, w2], axis=1), 0, None)
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)


# Pushes chart colours into the gutter so mipmapping and bilinear filtering never pull in background
def dilateGutter(image: np.ndarray, valid: np.ndarray, passes: int = 12) -> np.ndarray:
    filled = image.astype(np.float32) * valid[..., None]
    covered = valid.astype(np.float32)
    for _ in range(passes):
        total = cv2.boxFilter(filled, -1, (3, 3), normalize=False)
        count = cv2.boxFilter(covered, -1, (3, 3), normalize=False)
        grow = (covered == 0) & (count > 0)
        filled[grow] = total[grow] / count[grow, None]
        covered[grow] = 1
    return filled


# Bilinear lookup at pixel coordinates; cv2.remap maps are capped at 32767 per side, so lay them out as a block
def sampleImage(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    count = len(x)
    width = 4096
    rows = -(-count // width)
    mapX = np.full(rows * width, -1, np.float32)
    mapY = np.full(rows * width, -1, np.float32)
    mapX[:count], mapY[:count] = x - 0.5, y - 0.5
    sampled = cv2.remap(image, mapX.reshape(rows, width), mapY.reshape(rows, width), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return sampled.reshape(rows * width, -1)[:count]


def smoothstep(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def prepareTexels(positions: np.ndarray, faces: np.ndarray, size: int) -> TexelSet:
    vertexMap, newFaces, uvs = atlas(positions, faces, size)
    faceIds = rasterizeFaces(uvs, newFaces, size)
    rows, columns = np.nonzero(faceIds >= 0)
    texelFaces = faceIds[rows, columns]
    texelUv = np.stack([(columns + 0.5) / size, 1 - (rows + 0.5) / size], axis=1)
    corners = newFaces[texelFaces]
    weights = barycentric(texelUv, uvs[corners[:, 0]], uvs[corners[:, 1]], uvs[corners[:, 2]])
    original = vertexMap[corners]
    points = np.einsum("nk,nkd->nd", weights, positions[original])
    triangles = positions[faces]
    faceNormals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    faceNormals /= np.maximum(np.linalg.norm(faceNormals, axis=1, keepdims=True), 1e-12)
    # newFaces keeps xatlas's face order, so texel face indices address the original faces too
    return TexelSet(vertexMap, newFaces, uvs, size, rows, columns, texelFaces, weights, original, points, faceNormals[texelFaces])


def facingWeight(texels: TexelSet, position: np.ndarray, low: float = 0.1, high: float = 0.45) -> np.ndarray:
    toCamera = position - texels.points
    toCamera /= np.linalg.norm(toCamera, axis=1, keepdims=True)
    return smoothstep((texels.normals * toCamera).sum(1), low, high)


def fitTone(model: np.ndarray, photo: np.ndarray, confident: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gain, offset = np.ones(3), np.zeros(3)
    if confident.sum() > 500:
        for channel in range(3):
            design = np.stack([model[confident, channel], np.ones(int(confident.sum()))], axis=1)
            (gain[channel], offset[channel]), *_ = np.linalg.lstsq(design, photo[confident, channel], rcond=None)
        gain = np.clip(gain, 0.5, 2.0)
    return gain, offset


# Photo glasses split for texturing: the photo with its frame painted out, each pixel's nearest frame colour, and the mesh's frame vertices
@dataclass
class FrameSplit:
    removed: np.ndarray
    frameColour: np.ndarray
    frameVertices: np.ndarray


# Photo where the capture camera saw the surface; synthesised views (if any) and then the tone-matched model colours elsewhere
def shadeTexels(texels: TexelSet, vertexColors: np.ndarray, provenance: np.ndarray | None, camera: PhotoCamera, views: list[SynthesizedView] = (), facing: tuple[float, float] = (0.1, 0.45), frames: FrameSplit | None = None) -> BakedTexture:
    fallback = np.einsum("nk,nkd->nd", texels.weights, vertexColors[texels.corners].astype(np.float64))
    seen = np.ones(len(texels.points)) if provenance is None else np.einsum("nk,nk->n", texels.weights, (provenance[texels.corners] == int(Provenance.MONOCULAR_ESTIMATED)).astype(np.float64))
    x, y, _ = camera.project(texels.points)
    inside = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(inside, x, -1), np.where(inside, y, -1)
    softMask = cv2.GaussianBlur(cv2.erode(camera.mask.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 2)
    weight = facingWeight(texels, camera.position, *facing) * smoothstep(seen, 0.5, 1.0) * sampleImage(softMask, x, y).reshape(-1) * inside
    toneSamples = weight > 0.8
    if frames is None:
        photo = sampleImage(camera.image.astype(np.float32), x, y).reshape(-1, 3)
    else:
        # Frame geometry takes the photo's frame colour wherever it faces; everything else sees the photo with the frame painted out
        onFrame = np.einsum("nk,nk->n", texels.weights, frames.frameVertices[texels.corners].astype(np.float64)) > 0.5
        photo = np.where(onFrame[:, None], sampleImage(frames.frameColour.astype(np.float32), x, y).reshape(-1, 3), sampleImage(frames.removed.astype(np.float32), x, y).reshape(-1, 3))
        weight = np.where(onFrame & inside, 1.0, weight)
        toneSamples &= ~onFrame
    gain, offset = fitTone(fallback, photo, toneSamples)
    toned = np.clip(fallback * gain + offset, 0, 255)

    # Synthesised views share the unseen remainder in proportion to how squarely and visibly they see each texel
    rest, restWeight = toned * 1e-3, np.full(len(toned), 1e-3)
    for view in views:
        vx, vy, _ = view.camera.project(texels.points)
        ok = np.isfinite(vx) & np.isfinite(vy)
        vx, vy = np.where(ok, vx, -1), np.where(ok, vy, -1)
        distance = np.linalg.norm(texels.points - view.camera.position, axis=1)
        rendered = sampleImage(np.nan_to_num(view.distance, nan=-1.0).astype(np.float32), vx, vy).reshape(-1)
        visible = ok & (np.abs(rendered - distance) < 0.01 * distance)
        viewWeight = facingWeight(texels, view.camera.position, 0.2, 0.6) * visible * sampleImage(view.camera.mask.astype(np.float32), vx, vy).reshape(-1)
        rest += viewWeight[:, None] * sampleImage(view.camera.image.astype(np.float32), vx, vy).reshape(-1, 3)
        restWeight += viewWeight
    unseen = rest / restWeight[:, None]
    colors = weight[:, None] * photo + (1 - weight[:, None]) * unseen
    image = np.zeros((texels.size, texels.size, 3), np.float32)
    image[texels.rows, texels.columns] = colors
    covered = np.zeros((texels.size, texels.size), bool)
    covered[texels.rows, texels.columns] = True
    image = dilateGutter(image, covered)
    return BakedTexture(texels.vertexMap, texels.faces, texels.uvs, np.clip(image, 0, 255).astype(np.uint8), float((weight > 0.5).mean()), gain.tolist(), offset.tolist())


def harmonicFill(laplacian, values: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    from scipy.sparse import identity
    from scipy.sparse.linalg import cg

    free, fixed = np.nonzero(~anchors)[0], np.nonzero(anchors)[0]
    system = laplacian[free][:, free].tocsr() + identity(len(free)) * 1e-6
    coupling = laplacian[free][:, fixed].tocsr()
    result = values.astype(np.float64).copy()
    for channel in range(values.shape[1]):
        solution, _ = cg(system, -coupling @ values[fixed, channel], x0=np.full(len(free), values[fixed, channel].mean()), maxiter=1000, rtol=1e-5)
        result[free, channel] = solution
    return result


# Face-parsing classes grouped for colour fill: hair, skin, clothing; eyes, brows, lips, mouth and glasses name a region but lend no colour
fillGroups = {"hair": [13, 14], "skin": [1, 2, 8, 9, 16, 17], "cloth": [18]}
regionOnly = [3, 4, 5, 6, 7, 10, 11, 12, 15]


# Vertex colours for surface the photo did not see: the photo's colours where it saw the surface squarely, carried across
# the mesh by harmonic interpolation (a Laplace solve with those vertices fixed). With face-parsing classes, each unseen vertex
# first takes the class that reaches it (hair, skin or clothing, interpolated the same way) and then that class's colours only,
# so skin does not wash over the back of a head. Photo-derived but invented: the caller labels it as interpolated.
def diffusePhotoColours(positions: np.ndarray, faces: np.ndarray, provenance: np.ndarray | None, camera: PhotoCamera, frames: FrameSplit | None = None,
                        classes: np.ndarray | None = None, priorColours: np.ndarray | None = None, anchorFacing: float = 0.5) -> tuple[np.ndarray, dict]:
    import scipy.sparse as sparse

    triangles = positions[faces]
    faceNormals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], faceNormals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    toCamera = camera.position - positions
    toCamera /= np.linalg.norm(toCamera, axis=1, keepdims=True)
    facing = (normals * toCamera).sum(1)
    x, y, _ = camera.project(positions)
    inside = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(inside, x, -1), np.where(inside, y, -1)
    image = camera.image if frames is None else frames.removed
    photo = sampleImage(image.astype(np.float32), x, y).reshape(-1, 3).astype(np.float64)
    interior = sampleImage(cv2.erode(camera.mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), x, y).reshape(-1) > 0.99
    seen = np.ones(len(positions), bool) if provenance is None else provenance == int(Provenance.MONOCULAR_ESTIMATED)
    observed = seen & interior & inside
    if frames is not None:
        observed &= ~frames.frameVertices
    anchors = observed & (facing > anchorFacing)
    if anchors.sum() < 10 or anchors.all():
        return photo, {"applied": False, "anchors": int(anchors.sum())}
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    count = len(positions)
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64)
    laplacian = (sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency).tocsr()
    info = {"applied": True, "anchors": int(anchors.sum()), "semantic": classes is not None}
    if classes is None:
        return np.clip(np.where(anchors[:, None], photo, harmonicFill(laplacian, photo, anchors)), 0, 255), info

    height, width = classes.shape
    vertexClass = classes[np.clip(np.round(y - 0.5).astype(int), 0, height - 1), np.clip(np.round(x - 0.5).astype(int), 0, width - 1)]
    group = np.full(count, -1)
    for index, ids in enumerate(fillGroups.values()):
        group[np.isin(vertexClass, ids)] = index
    group[np.isin(vertexClass, regionOnly)] = list(fillGroups).index("skin")
    # Outside the face crop the photo still shows the body: count it as clothing
    group[vertexClass < 0] = list(fillGroups).index("cloth")
    # Classes hold even at grazing angles (hair along a head's outline), so every observed vertex labels; colours need square views
    labelAnchors = observed & (vertexClass != 0)
    oneHot = np.eye(len(fillGroups))[np.maximum(group, 0)] * (group >= 0)[:, None]
    if priorColours is None:
        votes = np.where(labelAnchors[:, None], oneHot, harmonicFill(laplacian, oneHot, labelAnchors))
    else:
        # The generator's own colours know the back of a head is hair; its blotches go: each unseen vertex takes the class whose
        # photo colour its generated colour is nearest, then the class map is smoothed over the surface with observed classes held
        means = np.stack([np.median(photo[labelAnchors & (group == index)], axis=0) if (labelAnchors & (group == index)).sum() >= 10 else np.full(3, np.inf) for index in range(len(fillGroups))])
        gain, offset = fitTone(priorColours.astype(np.float64), photo, anchors)
        toned = priorColours * gain + offset
        distance = ((toned[:, None, :] - np.where(np.isfinite(means), means, 1e6)[None]) ** 2).sum(-1)
        # Dark hair and a dark suit look alike: no clothing above the highest clothing the photo saw
        up = camera.up / np.linalg.norm(camera.up)
        clothAnchors = labelAnchors & (group == list(fillGroups).index("cloth"))
        if clothAnchors.any():
            distance[positions @ up > np.percentile(positions[clothAnchors] @ up, 99), list(fillGroups).index("cloth")] = np.inf
        guess = np.eye(len(fillGroups))[np.argmin(distance, axis=1)]
        votes = np.where(labelAnchors[:, None], oneHot, guess)
        walk = sparse.diags(1 / np.maximum(np.asarray(adjacency.sum(1)).ravel(), 1)) @ adjacency
        for _ in range(60):
            votes = np.where(labelAnchors[:, None], oneHot, 0.5 * votes + 0.5 * (walk @ votes))
    colours = photo.copy()
    # Class fields blend by their smoothed votes, so borders between hair, skin and clothing are soft rather than cut
    reached = votes.argmax(1)
    weights = votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    blended = np.zeros_like(photo)
    info["groups"] = {}
    for index, name in enumerate(fillGroups):
        groupAnchors = anchors & (group == index) & ~np.isin(vertexClass, regionOnly)
        info["groups"][name] = {"anchors": int(groupAnchors.sum()), "filled": int(((reached == index) & ~anchors).sum())}
        if groupAnchors.sum() < 10:
            groupAnchors = anchors
        blended += weights[:, index:index + 1] * harmonicFill(laplacian, photo, groupAnchors)
    colours[~anchors] = blended[~anchors]
    return np.clip(colours, 0, 255), info


def bakeTexture(positions: np.ndarray, faces: np.ndarray, vertexColors: np.ndarray, provenance: np.ndarray | None, camera: PhotoCamera, size: int = 2048) -> BakedTexture:
    return shadeTexels(prepareTexels(positions, faces, size), vertexColors, provenance, camera)


# Carries a coarse mesh's atlas onto a finer mesh on the same surface; each face uses the coarse face under its centroid, so seams stay seams
def transferAtlas(baked: BakedTexture, coarsePositions: np.ndarray, coarseFaces: np.ndarray, positions: np.ndarray, faces: np.ndarray, onSurface: np.ndarray | None = None) -> BakedTexture:
    import open3d as o3d

    surface = positions if onSurface is None else onSurface
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(coarsePositions.astype(np.float32)), o3d.core.Tensor(coarseFaces.astype(np.uint32)))
    centroids = surface[faces].mean(axis=1)
    parents = scene.compute_closest_points(o3d.core.Tensor(centroids.astype(np.float32)))["primitive_ids"].numpy().astype(np.int64)
    triangles = coarsePositions[coarseFaces[parents]]
    cornerUvs = np.zeros((len(faces), 3, 2))
    for corner in range(3):
        weights = barycentric(surface[faces[:, corner]], triangles[:, 0], triangles[:, 1], triangles[:, 2])
        cornerUvs[:, corner] = np.einsum("nk,nkd->nd", weights, baked.uvs[baked.faces[parents]])
    keys = np.concatenate([faces.reshape(-1, 1), np.round(cornerUvs.reshape(-1, 2) * 1e6)], axis=1).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    uvs = np.zeros((len(unique), 2))
    uvs[inverse.reshape(-1)] = cornerUvs.reshape(-1, 2)
    return BakedTexture(unique[:, 0], inverse.reshape(-1, 3), uvs, baked.image, baked.photoFraction, baked.toneGain, baked.toneOffset)
