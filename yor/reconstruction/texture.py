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
    normalImage: np.ndarray | None = None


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
    vertexPositions: np.ndarray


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
    # Slivers the unwrap flattened below a texel cover no texel centre, so renders read unpainted texels there (dark specks):
    # each one claims the free texels under its corners and centroid
    corners = pixels[faces]
    area = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1]) - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
    slivers = np.nonzero(area < 1.0)[0]
    for points in (corners[slivers, 0], corners[slivers, 1], corners[slivers, 2], corners[slivers].mean(1)):
        columns = np.clip(np.round(points[:, 0]).astype(int), 0, size - 1)
        rows = np.clip(np.round(points[:, 1]).astype(int), 0, size - 1)
        free = faceIds[rows, columns] < 0
        faceIds[rows[free], columns[free]] = slivers[free]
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
    # Interpolated vertex normals: flat face normals step at every triangle, and the photo weight built on them did too
    vertexNormals = smoothVertexNormals(positions, faces)
    normals = np.einsum("nk,nkd->nd", weights, vertexNormals[original])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return TexelSet(vertexMap, newFaces, uvs, size, rows, columns, texelFaces, weights, original, points, normals, positions[vertexMap])


# Area-weighted vertex normals, averaged over a few rings so marching-cubes terraces do not show in the weights
def smoothVertexNormals(positions: np.ndarray, faces: np.ndarray, rounds: int = 2) -> np.ndarray:
    import scipy.sparse as sparse

    triangles = positions[faces]
    faceNormals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], faceNormals)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(positions),) * 2).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64) + sparse.identity(len(positions))
    for _ in range(rounds):
        normals = adjacency @ normals
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


# Per-texel visibility from the photo camera: 1 where the texel is the first surface its ray meets, fading to 0 within 1 %
def photoVisibility(texels: TexelSet, camera: PhotoCamera, side: int = 2048, occluders: np.ndarray | None = None) -> np.ndarray:
    side = min(side, max(camera.image.shape[:2]))
    view = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), camera.position, camera.up, camera.fovyDegrees)
    _, _, _, firstHit = view.cast(texels.vertexPositions, texels.faces if occluders is None else texels.faces[occluders], side)
    x, y, _ = view.project(texels.points)
    ok = np.isfinite(x) & np.isfinite(y)
    rendered = sampleImage(np.nan_to_num(firstHit, nan=-1.0).astype(np.float32), np.where(ok, x, -1), np.where(ok, y, -1)).reshape(-1)
    distance = np.linalg.norm(texels.points - camera.position, axis=1)
    behind = (distance - rendered) / distance
    return np.where(ok & (rendered > 0), 1 - smoothstep(behind, 0.003, 0.01), 0.0)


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


# The bake's sensitivity knobs, searched by the adversarial critic (yor.evaluation.critic) and recorded with every texture
@dataclass
class BakeSettings:
    facingLow: float = 0.2
    facingHigh: float = 0.55
    detailGain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    detailScale: float = 0.004
    hairDepth: float = 0.55
    labelFacing: float = 0.0
    coreFraction: float = 0.006
    blendRounds: int = 60
    hairNormalStrength: float = 3.0

    def asDict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


# Photo glasses split for texturing: the photo with its frame painted out, each pixel's nearest frame colour, and the mesh's frame vertices
@dataclass
class FrameSplit:
    removed: np.ndarray
    frameColour: np.ndarray
    frameVertices: np.ndarray
    frameMask: np.ndarray | None = None


# Photo where the capture camera saw the surface; synthesised views (if any) and then the tone-matched model colours elsewhere
def shadeTexels(texels: TexelSet, vertexColors: np.ndarray, provenance: np.ndarray | None, camera: PhotoCamera, views: list[SynthesizedView] = (), facing: tuple[float, float] | None = None, frames: FrameSplit | None = None,
                vertexGroups: np.ndarray | None = None, classes: np.ndarray | None = None, detailInfo: dict | None = None, settings: BakeSettings | None = None) -> BakedTexture:
    settings = settings or BakeSettings()
    facing = facing or (settings.facingLow, settings.facingHigh)
    fallback = np.einsum("nk,nkd->nd", texels.weights, vertexColors[texels.corners].astype(np.float64))
    seen = photoVisibility(texels, camera)
    x, y, _ = camera.project(texels.points)
    inside = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(inside, x, -1), np.where(inside, y, -1)
    softMask = cv2.GaussianBlur(cv2.erode(camera.mask.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 2)
    weight = facingWeight(texels, camera.position, *facing) * seen * sampleImage(softMask, x, y).reshape(-1) * inside
    toneSamples = weight > 0.8
    if frames is None:
        photo = sampleImage(camera.image.astype(np.float32), x, y).reshape(-1, 3)
    else:
        # Frame geometry takes the photo's frame colour wherever it faces; everything else sees the photo with the frame painted out
        onFrame = np.einsum("nk,nk->n", texels.weights, frames.frameVertices[texels.corners].astype(np.float64)) > 0.5
        frameFaces = frames.frameVertices[texels.vertexMap][texels.faces].all(1)
        if frameFaces.any() and not frameFaces.all():
            # Behind a thin frame built from the photo, the painted-out photo is the skin's colour: the frame does not occlude it
            headSeen = photoVisibility(texels, camera, occluders=~frameFaces)
            seen = np.where(onFrame, seen, headSeen)
            weight = facingWeight(texels, camera.position, *facing) * seen * sampleImage(softMask, x, y).reshape(-1) * inside
            toneSamples = weight > 0.8
        frameColour = sampleImage(frames.frameColour.astype(np.float32), x, y).reshape(-1, 3)
        if frames.frameMask is not None:
            # Where the 3D frame lands on the photo's own frame, the photo's pixels (reflections, edges) are the frame's colour
            onPhotoFrame = sampleImage(cv2.dilate(frames.frameMask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), x, y).reshape(-1) > 0.5
            frameColour = np.where((onPhotoFrame & (seen > 0.5))[:, None], sampleImage(camera.image.astype(np.float32), x, y).reshape(-1, 3), frameColour)
        photo = np.where(onFrame[:, None], frameColour, sampleImage(frames.removed.astype(np.float32), x, y).reshape(-1, 3))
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
    if vertexGroups is not None and classes is not None:
        detail, stats = exemplarDetail(texels, vertexGroups, classes, camera, weight, sigmaFraction=settings.detailScale)
        texelGroup = np.einsum("nk,nkg->ng", texels.weights, np.eye(len(fillGroups))[vertexGroups[texels.corners]]).argmax(1)
        unseen = unseen + detail * np.asarray(settings.detailGain, float)[texelGroup][:, None]
        if detailInfo is not None:
            detailInfo.update(stats)
    colors = weight[:, None] * photo + (1 - weight[:, None]) * unseen
    image = np.zeros((texels.size, texels.size, 3), np.float32)
    image[texels.rows, texels.columns] = colors
    covered = np.zeros((texels.size, texels.size), bool)
    covered[texels.rows, texels.columns] = True
    image = dilateGutter(image, covered)
    normalImage = None
    if vertexGroups is not None:
        reliefTexels = np.zeros((texels.size, texels.size), bool)
        texelGroup = np.einsum("nk,nkg->ng", texels.weights, np.eye(len(fillGroups))[vertexGroups[texels.corners]]).argmax(1)
        # Hair only: a dark suit's high-pass is mostly sensor noise and compression, which lit as relief reads as spots
        reliefTexels[texels.rows, texels.columns] = texelGroup == list(fillGroups).index("hair")
        normalImage = strandNormalMap(image, reliefTexels, covered, strength=settings.hairNormalStrength)
        if detailInfo is not None:
            detailInfo["normalMap"] = {"groups": ["hair"], "strength": settings.hairNormalStrength, "texels": int(reliefTexels.sum()), "source": "texture luminance high-pass (shading cue, not measured relief)"}
    return BakedTexture(texels.vertexMap, texels.faces, texels.uvs, np.clip(image, 0, 255).astype(np.uint8), float((weight > 0.5).mean()), gain.tolist(), offset.tolist(), normalImage)


# Tangent-space normal map from the texture's own fine luminance (bright strands and weave read as raised). It changes
# shading only, never geometry, so a strand pattern cannot become the bumps that photo relief made of a patterned tie.
def strandNormalMap(image: np.ndarray, region: np.ndarray, covered: np.ndarray, sigma: float = 2.0, strength: float = 4.0) -> np.ndarray:
    luminance = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
    height = luminance - cv2.GaussianBlur(luminance, (0, 0), 3 * sigma)
    height = cv2.GaussianBlur(height, (0, 0), 0.5 * sigma)
    fade = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.0)
    height *= fade
    # Rows run down the image while v runs up: green (+v) takes the negated row gradient, as glTF's convention expects
    du = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8
    dv = -cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    normal = np.stack([-strength * du, -strength * dv, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    encoded = ((normal * 0.5 + 0.5) * 255).round().astype(np.uint8)
    encoded[~covered] = (128, 128, 255)
    return encoded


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
                        classes: np.ndarray | None = None, priorColours: np.ndarray | None = None, anchorFacing: float = 0.5, settings: BakeSettings | None = None) -> tuple[np.ndarray, dict]:
    import scipy.sparse as sparse

    settings = settings or BakeSettings()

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
    labelAnchors = observed & (vertexClass != 0) & (facing > settings.labelFacing)
    oneHot = np.eye(len(fillGroups))[np.maximum(group, 0)] * (group >= 0)[:, None]
    up = camera.up / np.linalg.norm(camera.up)
    vertexHeight = positions @ up
    clothIndex, skinIndex = list(fillGroups).index("cloth"), list(fillGroups).index("skin")
    clothAnchors = labelAnchors & (group == clothIndex)
    clothCeiling = np.percentile(vertexHeight[clothAnchors], 99) if clothAnchors.any() else np.inf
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
        distance[vertexHeight > clothCeiling, clothIndex] = np.inf
        guess = np.eye(len(fillGroups))[np.argmin(distance, axis=1)]
        votes = np.where(labelAnchors[:, None], oneHot, guess)
    hairIndex = list(fillGroups).index("hair")
    hairAnchors = labelAnchors & (group == hairIndex)
    hairRule = backOfHead(positions, camera, hairAnchors, depthFraction=settings.hairDepth)
    if hairRule is not None:
        votes[hairRule & ~labelAnchors] = np.eye(len(fillGroups))[hairIndex]
        info["hairRuleVertices"] = int((hairRule & ~labelAnchors).sum())
        # And the converse: no hair below the lowest hair the photo saw (long hair lowers that floor itself). Black hair and a
        # black suit are the same colour, so colour alone would carry hair down the back
        floor = np.percentile(vertexHeight[hairAnchors], 1) - 0.02 * np.ptp(vertexHeight)
        below = (vertexHeight < floor) & ~labelAnchors
        votes[below, hairIndex] = 0
        # Between the collar and the hairline a head is neck, jaw and ears: skin, never the suit
        empty = below & (votes.sum(1) == 0)
        votes[empty] = np.eye(len(fillGroups))[np.where(vertexHeight[empty] > clothCeiling, skinIndex, clothIndex)]
        info["belowHairVertices"] = int(below.sum())
    walk = sparse.diags(1 / np.maximum(np.asarray(adjacency.sum(1)).ravel(), 1)) @ adjacency
    for _ in range(settings.blendRounds):
        votes = np.where(labelAnchors[:, None], oneHot, 0.5 * votes + 0.5 * (walk @ votes))
    # Smoothing carries the suit up the neck; the collar line the photo saw stays its upper edge
    aboveCollar = (vertexHeight > clothCeiling) & ~labelAnchors
    votes[aboveCollar, clothIndex] = 0
    bare = aboveCollar & (votes.sum(1) < 1e-6)
    votes[bare] = np.eye(len(fillGroups))[skinIndex]
    colours = photo.copy()
    # Class fields blend by their smoothed votes, so borders between hair, skin and clothing are soft rather than cut
    reached = votes.argmax(1)
    weights = votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    blended = np.zeros_like(photo)
    info["groups"] = {}
    # Colours come from well inside each class: at a hairline or collar the pixels mix two classes and would grey the fill
    core = max(3, int(round(settings.coreFraction * max(height, width))))
    for index, (name, ids) in enumerate(fillGroups.items()):
        classMask = (np.isin(classes, ids) | ((classes < 0) if name == "cloth" else False)).astype(np.uint8)
        interior = sampleImage(cv2.erode(classMask, np.ones((2 * core + 1, 2 * core + 1), np.uint8)).astype(np.float32), x, y).reshape(-1) > 0.99
        groupAnchors = anchors & (group == index) & ~np.isin(vertexClass, regionOnly) & interior
        info["groups"][name] = {"anchors": int(groupAnchors.sum()), "filled": int(((reached == index) & ~anchors).sum())}
        if groupAnchors.sum() < 10:
            groupAnchors = anchors
        blended += weights[:, index:index + 1] * harmonicFill(laplacian, photo, groupAnchors)
    colours[~anchors] = blended[~anchors]
    info["vertexGroups"] = reached.astype(np.uint8)
    return np.clip(colours, 0, 255), info


# Fine detail for texels the photo did not see: interpolated colours are smooth paint, so each class (hair, skin, clothing)
# borrows the photo's own high frequencies (the image minus its blur) from a patch of that class. Texels address the patch by
# their place on a cylinder about the class's vertical axis, scaled to the photo's pixel density there, so strands stay
# vertical and the weave keeps its size; mirrored tiling has no seams, and the cylinder's own seam faces the camera.
def exemplarDetail(texels: TexelSet, vertexGroups: np.ndarray, classes: np.ndarray, camera: PhotoCamera, photoWeight: np.ndarray, sigmaFraction: float = 0.004) -> tuple[np.ndarray, dict]:
    image = camera.image.astype(np.float32)
    height, width = image.shape[:2]
    sigma = max(1.5, sigmaFraction * max(height, width))
    detailImage = image - cv2.GaussianBlur(image, (0, 0), sigma)
    texelGroup = np.zeros((len(texels.points), len(fillGroups)))
    for corner in range(3):
        texelGroup[np.arange(len(texelGroup)), vertexGroups[texels.corners[:, corner]]] += texels.weights[:, corner]
    texelGroup = texelGroup.argmax(1)
    up = camera.up / np.linalg.norm(camera.up)
    forward = -camera.position / np.linalg.norm(camera.position)
    right = np.cross(forward, up)
    focal = (height / 2) / np.tan(np.radians(camera.fovyDegrees) / 2)
    detail = np.zeros((len(texels.points), 3))
    stats: dict = {}
    for index, (name, ids) in enumerate(fillGroups.items()):
        members = (texelGroup == index) & (photoWeight < 0.999)
        if not members.any():
            continue
        mask = np.isin(classes, ids) | ((classes < 0) if name == "cloth" else False)
        patch = largestPatch(mask, detailImage, colourImage=image)
        if patch is None:
            stats[name] = {"applied": False, "reason": "no clean patch of this class in the photo"}
            continue
        points = texels.points[members]
        axis = np.median(points, axis=0)
        offset = points - axis
        across, along, vertical = offset @ right, offset @ forward, offset @ up
        radius = np.median(np.hypot(across, along))
        # Angle measured from the back, so the wrap (and its seam) lands on the front, where the photo covers it
        angle = np.arctan2(across, along)
        pixelsPerUnit = focal / float(np.median(np.linalg.norm(points - camera.position, axis=1)))
        u, v = angle * radius * pixelsPerUnit, -vertical * pixelsPerUnit
        tile = randomPhaseTile(patch, seed=index)
        side = tile.shape[0]
        # The tile is periodic, so wrapping the coordinates leaves no seam (one extra column closes the bilinear wrap)
        wrapped = np.concatenate([tile, tile[:, :1]], axis=1)
        wrapped = np.concatenate([wrapped, wrapped[:1]], axis=0)
        detail[members] = sampleImage(wrapped, np.mod(u, side) + 0.5, np.mod(v, side) + 0.5).reshape(-1, 3)
        stats[name] = {"applied": True, "patchPx": int(patch.shape[0]), "texels": int(members.sum()), "detailRms": round(float(np.sqrt((patch ** 2).mean())), 2)}
    return detail, {"sigmaPx": round(sigma, 2), "groups": stats}


# The most uniform square window wholly inside a class mask (None if even a small one does not fit). Uniform means the local
# detail energy varies least across the window, so a mouth, an eye or a tie knot is never chosen as a class's texture.
def largestPatch(mask: np.ndarray, detailImage: np.ndarray, minSide: int = 24, maxSide: int = 192, colourImage: np.ndarray | None = None) -> np.ndarray | None:
    inside = cv2.distanceTransform(cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)), cv2.DIST_C, 3)
    half = min(int(inside.max()), maxSide // 2)
    if 2 * half < minSide:
        return None
    energy = cv2.GaussianBlur((detailImage ** 2).sum(-1), (0, 0), max(2.0, half / 8))
    side = 2 * half + 1
    mean = cv2.boxFilter(energy, -1, (side, side))
    spread = np.sqrt(np.maximum(cv2.boxFilter(energy ** 2, -1, (side, side)) - mean ** 2, 0)) / np.maximum(mean, 1e-6)
    spread[inside < half] = np.inf
    # The window must also look like most of the class: a tie is as uniform as the suit around it but is not the suit's texture
    if colourImage is not None:
        windowColour = cv2.boxFilter(colourImage.astype(np.float32), -1, (side, side))
        offset = np.linalg.norm(windowColour - np.median(colourImage[mask], axis=0), axis=-1)
        typical = offset <= np.percentile(offset[(inside >= half)], 30) if (inside >= half).any() else np.ones_like(mask)
        spread[~typical] = np.inf
        if not np.isfinite(spread).any():
            return None
    # Of the even windows, the one whose detail strength is the class's median: the most even window is also the flattest, and
    # the critic found unseen surface flatter than the photo with it (a beard-free cheek stood in for stubbled skin)
    valid = np.isfinite(spread)
    even = valid & (spread <= np.percentile(spread[valid], 50))
    target = np.percentile(mean[valid], 50)
    closeness = np.where(even, np.abs(mean - target), np.inf)
    row, column = np.unravel_index(np.argmin(closeness), closeness.shape)
    return np.ascontiguousarray(detailImage[row - half:row + half, column - half:column + half])


# Random-phase noise (Galerne, Gousseau and Morel 2011): the patch's amplitude spectrum with one random phase added to every
# channel. It keeps grain size, strand direction and colour correlation, copies no structure, and is periodic, so it tiles
# without seams. A Hann window first keeps the patch's borders from adding a cross to the spectrum.
def randomPhaseTile(patch: np.ndarray, seed: int = 0) -> np.ndarray:
    side = patch.shape[0]
    window = np.outer(np.hanning(side), np.hanning(side))[..., None]
    centred = patch - patch.mean(axis=(0, 1))
    spectrum = np.fft.fft2(centred * window, axes=(0, 1))
    noisePhase = np.angle(np.fft.fft2(np.random.default_rng(seed).standard_normal((side, side))))[..., None]
    tile = np.real(np.fft.ifft2(spectrum * np.exp(1j * noisePhase), axes=(0, 1)))
    rms = np.sqrt((centred ** 2).mean())
    return (tile * rms / max(np.sqrt((tile ** 2).mean()), 1e-6)).astype(np.float32)


# The back half of the head, from the lowest hair the photo saw (about ear level) up, is hair: a generator's colours there
# are often skin, and interpolating from a front view lets the face's skin flood round the head. None without seen hair.
def backOfHead(positions: np.ndarray, camera: PhotoCamera, hairAnchors: np.ndarray, minAnchors: int = 50, depthFraction: float = 0.45) -> np.ndarray | None:
    if hairAnchors.sum() < minAnchors:
        return None
    up = camera.up / np.linalg.norm(camera.up)
    forward = -camera.position / np.linalg.norm(camera.position)
    height, depth = positions @ up, positions @ forward
    head = height >= np.percentile(height[hairAnchors], 10)
    front, back = depth[head].min(), depth[head].max()
    return head & (depth > front + depthFraction * (back - front))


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
    return BakedTexture(unique[:, 0], inverse.reshape(-1, 3), uvs, baked.image, baked.photoFraction, baked.toneGain, baked.toneOffset, baked.normalImage)
