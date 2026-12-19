from __future__ import annotations

import cv2
import numpy as np

from yor.reconstruction.texture import PhotoCamera

# Eyeglasses in single-view texturing. The generated prior has its own 3D frame that never sits exactly on the photo's,
# so photo frame pixels painted by plain projection land on skin (a ghost frame) while the 3D frame takes skin colour.
# Here the photo's frame comes from face parsing, the prior's from where its surface stands proud of what lies behind.


def otsuThreshold(values: np.ndarray) -> float:
    histogram, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(histogram)
    mean = np.cumsum(histogram * centres)
    total, totalMean = weight[-1], mean[-1]
    between = (totalMean * weight - mean * total) ** 2 / np.maximum(weight * (total - weight), 1e-12)
    return float(centres[np.argmax(between[:-1])])


# Face parsing on a square crop around the MediaPipe landmarks; returns full-image eyeglasses probability and the dark frame inside it
def photoGlasses(imageRgb: np.ndarray, landmarksPx: np.ndarray, parser) -> dict:
    from yor.models.adapters.faceParsing import labels

    height, width = imageRgb.shape[:2]
    low, high = landmarksPx.min(0), landmarksPx.max(0)
    centre, half = (low + high) / 2, 0.9 * float((high - low).max())
    x0, y0 = np.maximum((centre - half).astype(int), 0)
    x1, y1 = np.minimum((centre + half).astype(int), [width, height])
    probabilities = parser.run(imageRgb[y0:y1, x0:x1])
    glasses = np.zeros((height, width), np.float32)
    glasses[y0:y1, x0:x1] = probabilities[labels.index("eye_g")]
    classes = np.full((height, width), -1, np.int8)
    classes[y0:y1, x0:x1] = probabilities.argmax(0)
    region = glasses > 0.5
    if region.sum() < 200:
        return {"found": False, "classes": classes, "glassesPixels": int(region.sum())}
    return {"found": True, "classes": classes, "glasses": glasses, "box": [int(x0), int(y0), int(x1), int(y1)], **frameInRegion(imageRgb, region)}


# Without face parsing: a rim must run under both eyes to count, and then each lens rim is traced as a closed contour, so
# the frame mask (and the 3D frame built from it) has the photo's size and shape rather than a generator's guess
def ruleGlasses(imageRgb: np.ndarray, landmarksPx: np.ndarray, foreground: np.ndarray, minScore: float = 0.45) -> dict:
    from yor.reconstruction.semantics import frameFromRims, lowerRimScores, rimContours, ruleClasses

    scores = lowerRimScores(imageRgb, landmarksPx)
    found = min(scores) >= minScore
    result = {"found": found, "lowerRimScores": [round(v, 3) for v in scores]}
    region = None
    if found:
        rims = rimContours(imageRgb, landmarksPx)
        frame, frameInfo = frameFromRims(imageRgb, landmarksPx, rims)
        lenses = frameInfo.pop("lenses")
        result["frameFront"] = frameInfo.pop("front")
        region = lenses | frame
        luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        contrast = float(luminance[lenses & ~frame].mean() - luminance[frame].mean()) if frame.any() else 0.0
        result.update({"glasses": region.astype(np.float32), "frame": frame, "rims": rims, "frameShape": frameInfo, "rimConfidence": [rim["confidence"] for rim in rims],
                       "frameContrast": contrast, "glassesPixels": int(region.sum()), "framePixels": int(frame.sum())})
    classes, info = ruleClasses(imageRgb, foreground, landmarksPx, region)
    result.update({"classes": classes, "classSource": info})
    return result


# The eyeglasses region covers lenses too. The frame is the thin dark structure in it: a black-hat (closing minus image)
# wider than a rim lifts rims and temples but not broad shadows behind a lens; Otsu splits its response inside the region
def frameInRegion(imageRgb: np.ndarray, region: np.ndarray, outerRing: bool = True) -> dict:
    columns = np.nonzero(region.any(0))[0]
    kernel = int(2 * round(0.06 * (columns.max() - columns.min())) + 1)
    luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blackHat = cv2.morphologyEx(luminance, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))
    band = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    threshold = otsuThreshold(blackHat[band])
    frame = band & (blackHat > threshold)
    # Rims that touch eyebrows or hair escape the black-hat; a parsed region's outer ring is the rim, so its dark part is frame
    if outerRing:
        frame |= rimRing(region, luminance, columns)
    frame = cv2.morphologyEx(frame.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    contrast = float(luminance[region & ~frame].mean() - luminance[frame].mean()) if frame.any() and (region & ~frame).any() else 0.0
    return {"frame": frame, "blackHatKernelPx": kernel, "blackHatThreshold": threshold, "frameContrast": contrast, "glassesPixels": int(region.sum()), "framePixels": int(frame.sum())}


def rimRing(region: np.ndarray, luminance: np.ndarray, columns: np.ndarray) -> np.ndarray:
    filled = region.astype(np.uint8).copy()
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    band = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring = cv2.distanceTransform(filled, cv2.DIST_L2, 5) < 0.035 * (columns.max() - columns.min())
    return band & ring & (luminance <= otsuThreshold(luminance[region]))


# Photo with the frame painted out (skin and eyes continued inward) and an image of the frame's colour
def splitFrameImages(imageRgb: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Grown past the rim's own edge: lens bevels catch light just inside it, and a generator reads those glints as a frame
    scale = max(imageRgb.shape[:2]) / 1024
    grown = cv2.dilate(frame.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(4 * scale)))
    removed = cv2.inpaint(cv2.cvtColor(imageRgb, cv2.COLOR_RGB2BGR), grown, max(3.0, 4 * scale), cv2.INPAINT_TELEA)
    eroded = cv2.erode(frame.astype(np.uint8), np.ones((3, 3), np.uint8))
    core = eroded if eroded.sum() > 0.2 * frame.sum() else frame.astype(np.uint8)
    # Colours come from the darker half of the frame, so stray lens or skin pixels in the mask never tint the 3D frame
    luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY)
    core = (core.astype(bool) & (luminance <= np.median(luminance[core.astype(bool)]))).astype(np.uint8)
    # One robust colour: per-pixel samples carry lens reflections and skin seen through the rim's edge
    colour = np.median(imageRgb[core.astype(bool)], axis=0) if core.any() else np.median(imageRgb[frame], axis=0)
    frameColour = np.broadcast_to(colour.astype(np.uint8), imageRgb.shape).copy()
    return cv2.cvtColor(removed, cv2.COLOR_BGR2RGB), frameColour


# How far each pixel's surface stands in front of the surface a grey closing finds behind it (thin, proud structures)
# Misses take their nearest hit's distance first, so a silhouette (a nose in profile) does not stand proud of the background
def protrusion(distance: np.ndarray, hit: np.ndarray, kernelPx: int) -> np.ndarray:
    _, nearest = cv2.distanceTransformWithLabels((~hit).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    rows, columns = np.nonzero(hit)
    order = np.zeros(nearest.max() + 1, np.int64)
    order[nearest[rows, columns]] = np.arange(len(rows))
    filled = distance[rows[order[nearest]], columns[order[nearest]]]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernelPx, kernelPx))
    closed = cv2.morphologyEx(filled.astype(np.float32), cv2.MORPH_CLOSE, kernel)
    return np.where(hit, closed - filled, 0.0)


def orbitCamera(camera: PhotoCamera, azimuthDeg: float, elevationDeg: float) -> PhotoCamera:
    from scipy.spatial.transform import Rotation

    up = camera.up / np.linalg.norm(camera.up)
    right, _, _ = camera.axes()
    rotation = Rotation.from_rotvec(np.radians(azimuthDeg) * up) * Rotation.from_rotvec(np.radians(elevationDeg) * -right)
    return PhotoCamera(camera.image, camera.mask, rotation.apply(camera.position), up, camera.fovyDegrees)


# Vertices of the prior's 3D frame: proud of the face where the photo has glasses (front), then proud thin structures
# seen from orbiting views, inside the band of heights and widths the front frame spans
def priorFrameVertices(positions: np.ndarray, faces: np.ndarray, camera: PhotoCamera, glassesMask: np.ndarray, frameMask: np.ndarray, side: int = 1024, templeFraction: float = 0.25) -> tuple[np.ndarray, dict]:
    hit, triangles, weights, distance = camera.cast(positions, faces, side)
    mask = cv2.resize(glassesMask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    columns = np.nonzero(mask.any(0))[0]
    if len(columns) < 4:
        return np.zeros(len(positions), bool), {"applied": False, "reason": "no glasses region at the prior's resolution"}
    glassesWidth = columns.max() - columns.min()
    kernel = int(2 * round(0.07 * glassesWidth) + 1)
    # Seeds stay near the photo's rims (the prior's frame is close to them after the head fit), which keeps the nose out
    rims = cv2.resize(frameMask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    region = cv2.dilate(rims, np.ones((kernel, kernel), np.uint8)).astype(bool) & hit
    proud = protrusion(distance, hit, kernel)
    threshold = otsuThreshold(proud[region])
    front = region & (proud > threshold)
    frame = np.zeros(len(positions), bool)
    frame[faces[triangles[front]].reshape(-1)] = True
    if frame.sum() < 20:
        return frame, {"applied": False, "reason": "the prior has no frame standing proud of the face"}
    seedMask = frame.copy()
    seeds = positions[frame]
    up = camera.up / np.linalg.norm(camera.up)
    right, _, _ = camera.axes()
    height, across = seeds @ up, seeds @ right
    span = height.max() - height.min()
    inBand = (np.abs(positions @ up - np.median(height)) < 0.75 * span) & (np.abs(positions @ right - np.median(across)) < 0.6 * (across.max() - across.min()))
    views = 1
    for azimuth in (-90, -75, -45, -20, 20, 45, 75, 90):
        for elevation in (-15, 15):
            view = orbitCamera(camera, azimuth, elevation)
            viewHit, viewTriangles, _, viewDistance = view.cast(positions, faces, side)
            # Temples lie close along the head, far less proud than the rims stand off the eyes
            viewProud = protrusion(viewDistance, viewHit, kernel) > templeFraction * threshold
            flagged = np.zeros(len(positions), bool)
            flagged[faces[viewTriangles[viewProud]].reshape(-1)] = True
            frame |= flagged & inBand
            views += 1
    # Keep only flagged pieces joined to the front frame: a proud nostril or collar seen from the side is not eyewear
    import scipy.sparse as sparse
    from scipy.sparse.csgraph import connected_components

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = edges[frame[edges[:, 0]] & frame[edges[:, 1]]]
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(positions), len(positions)))
    _, component = connected_components(graph, directed=False)
    seedComponents = np.unique(component[seedMask])
    frame &= np.isin(component, seedComponents)
    return frame, {"applied": True, "kernelPx": kernel, "protrusionThreshold": float(threshold), "frontSeedVertices": int(len(seeds)), "frameVertices": int(frame.sum()), "views": views}


# A 3D frame built from the photo's own frame mask, for a head generated from the photo with its frame painted out. The front
# is the mask extruded to a frame's thickness on a plane set in front of the nose bridge and the outer eye corners; the temples
# are tubes from the frame's outer ends to behind the ears, kept off the head. Every size is relative to the face's width.
def buildFrameMesh(positions: np.ndarray, faces: np.ndarray, camera: PhotoCamera, frameMask: np.ndarray, landmarksPx: np.ndarray, frameShape: dict, side: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    from yor.reconstruction.texture import sampleImage, smoothVertexNormals

    height, width = frameMask.shape
    view = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), camera.position, camera.up, camera.fovyDegrees)
    hit, _, _, distance = view.cast(positions, faces, side)
    right, up, forward = camera.axes()
    focal = (height / 2) / np.tan(np.radians(camera.fovyDegrees) / 2)

    def rayDirection(pixel: np.ndarray) -> np.ndarray:
        direction = forward + (pixel[0] - width / 2) / focal * right - (pixel[1] - height / 2) / focal * up
        return direction / np.linalg.norm(direction)

    def surfacePoint(pixel: np.ndarray) -> np.ndarray | None:
        row, column = int(np.clip(pixel[1] * side / height, 0, side - 1)), int(np.clip(pixel[0] * side / width, 0, side - 1))
        rows, columns = np.nonzero(hit[max(0, row - 6):row + 7, max(0, column - 6):column + 7])
        if not len(rows):
            return None
        t = float(np.median(distance[max(0, row - 6):row + 7, max(0, column - 6):column + 7][rows, columns]))
        return camera.position + t * rayDirection(pixel)

    anchors = {i: surfacePoint(landmarksPx[i]) for i in (168, 33, 263, 234, 454, 127, 356)}
    if any(anchors[i] is None for i in (168, 33, 263, 234, 454)):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), {"applied": False, "reason": "the head is not under the eye landmarks"}
    faceWidth = float(np.linalg.norm(anchors[234] - anchors[454]))
    toCamera = lambda point: np.array([(point - camera.position) @ right, (point - camera.position) @ up, (point - camera.position) @ forward])
    # Front plane: about 4 mm before the bridge of the nose and 17 mm before the outer eye corners on a 140 mm face
    planePoints = np.array([toCamera(anchors[168]) - [0, 0, 0.03 * faceWidth], toCamera(anchors[33]) - [0, 0, 0.12 * faceWidth], toCamera(anchors[263]) - [0, 0, 0.12 * faceWidth]])
    (a, b, c) = np.linalg.solve(np.c_[planePoints[:, :2], np.ones(3)], planePoints[:, 2])
    thickness = 0.03 * faceWidth

    # The frame never cuts the face: where the head stands closer than the frame's back, the whole frame moves forward
    rows, columns = np.nonzero(frameMask)
    sample = np.random.default_rng(0).choice(len(rows), min(len(rows), 20000), replace=False)
    pixels = np.stack([columns[sample] + 0.5, rows[sample] + 0.5], axis=1)
    small = (pixels * side / np.array([width, height])).astype(int).clip(0, side - 1)
    headDistance = distance[small[:, 1], small[:, 0]]
    directions = np.stack([rayDirection(p) for p in pixels[::max(1, len(pixels) // 4000)]])
    headDepth = (headDistance[::max(1, len(pixels) // 4000), None] * directions) @ forward
    rx, ry = (directions @ right) / (directions @ forward), (directions @ up) / (directions @ forward)
    planeDepth = c / (1 - a * rx - b * ry)
    clearance = 0.008 * faceWidth
    # A percentile, not the maximum: a few rays grazing the nose's silhouette land on the far background
    overlap = np.nanpercentile(planeDepth + thickness / 2 + clearance - headDepth, 99) if np.isfinite(headDepth).any() else 0.0
    shift = max(0.0, float(overlap))
    c -= shift

    # Signed distance to the extruded mask on a voxel grid in camera space, then marching cubes
    voxel = 0.003 * faceWidth
    signed = cv2.distanceTransform((~frameMask).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(frameMask.astype(np.uint8), cv2.DIST_L2, 5)
    depthRange = planeDepth.min() - shift - thickness, planeDepth.max() - shift + thickness
    corners = np.array([[columns.min() - 4, rows.min() - 4], [columns.max() + 4, rows.max() + 4]], float)
    nearDepth = depthRange[0]
    xs = np.arange((corners[0, 0] - width / 2) / focal * depthRange[1], (corners[1, 0] - width / 2) / focal * depthRange[1], voxel)
    ys = np.arange(-(corners[1, 1] - height / 2) / focal * depthRange[1], -(corners[0, 1] - height / 2) / focal * depthRange[1], voxel)
    zs = np.arange(nearDepth, depthRange[1], voxel)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    u, v = width / 2 + focal * gx / gz, height / 2 - focal * gy / gz
    planar = sampleImage(signed.astype(np.float32), u.ravel() + 0.5, v.ravel() + 0.5).reshape(gx.shape) * gz / focal
    planar = np.where((u < 0) | (u >= width) | (v < 0) | (v >= height), 10 * voxel, planar)
    across = np.abs(gz - (a * gx + b * gy + c)) - thickness / 2
    field = np.maximum(planar, across)
    if field.min() >= 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), {"applied": False, "reason": "the frame mask is thinner than the voxel grid"}
    vertices, frontFaces, _, _ = marching_cubes(np.pad(field, 1, constant_values=10 * voxel), 0.0)
    vertices = (vertices - 1) * voxel + np.array([xs[0], ys[0], zs[0]])
    frontPositions = camera.position + vertices[:, :1] * right + vertices[:, 1:2] * up + vertices[:, 2:3] * forward
    frontFaces = frontFaces[:, ::-1]

    # Temples: from each outer rim end, along the head's side to behind the ear and down, pushed clear of the head surface
    tree = cKDTree(positions)
    headNormals = smoothVertexNormals(positions, faces)
    backward = np.cross(right, up)
    backward = backward if backward @ forward > 0 else -backward
    radius = 0.009 * faceWidth
    templePositions, templeFaces = [], []
    for temple, sideSign in zip(frameShape["temples"], (-1.0, 1.0)):
        ray = rayDirection(np.asarray(temple["start"], float))
        rx, ry = (ray @ right) / (ray @ forward), (ray @ up) / (ray @ forward)
        startPoint = camera.position + ray / (ray @ forward) * (c / (1 - a * rx - b * ry) + thickness / 4)
        # The ear sits on the side of the head about halfway back: the widest head point at the temple's height and that depth
        heightAt, depthAt = positions @ up, positions @ backward
        level = np.abs(heightAt - startPoint @ up) < 0.04 * faceWidth
        level &= np.abs(positions @ right - startPoint @ right) < 0.5 * faceWidth
        if level.sum() < 10:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), {"applied": False, "reason": "no head beside the frame for the temples"}
        middle = depthAt[level].min() + 0.5 * np.ptp(depthAt[level])
        band = level & (np.abs(depthAt - middle) < 0.05 * faceWidth)
        candidates = np.nonzero(band if band.any() else level)[0]
        widest = candidates[np.argmax(sideSign * (positions[candidates] @ right))]
        end = positions[widest] + sideSign * (radius + clearance) * right
        path = [startPoint + (end - startPoint) * t for t in np.linspace(0, 1, 16)]
        path += [end + 0.06 * faceWidth * backward * t - 0.12 * faceWidth * up * t for t in np.linspace(0.25, 1, 4)]
        path = np.array(path)
        for _ in range(6):
            _, nearest = tree.query(path)
            standoff = ((path - positions[nearest]) * headNormals[nearest]).sum(1)
            push = np.maximum(0, radius + clearance - standoff)
            push[0] = 0
            path += push[:, None] * headNormals[nearest]
            path[1:-1] = 0.5 * path[1:-1] + 0.25 * (path[:-2] + path[2:])
        tubeVertices, tubeFaces = tubeMesh(path, radius)
        templeFaces.append(tubeFaces + len(frontPositions) + sum(len(p) for p in templePositions))
        templePositions.append(tubeVertices)
    allPositions = np.concatenate([frontPositions] + templePositions)
    allFaces = np.concatenate([frontFaces] + templeFaces).astype(np.int64)
    # 0 front (its outline is the photo's), 1 temples (placed by rule)
    part = np.concatenate([np.zeros(len(frontPositions), np.uint8)] + [np.ones(len(p), np.uint8) for p in templePositions])
    return allPositions, allFaces, part, {"applied": True, "faceWidth": round(faceWidth, 5), "thickness": round(thickness, 5), "forwardShift": round(shift, 5),
                                          "frontFaces": int(len(frontFaces)), "templeFaces": int(sum(len(f) for f in templeFaces)), "voxel": round(voxel, 6)}


# A closed tube of the given radius along a polyline (rotation-minimising frames, capped ends)
def tubeMesh(path: np.ndarray, radius: float, sides: int = 12) -> tuple[np.ndarray, np.ndarray]:
    tangents = np.gradient(path, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    normal = np.cross(tangents[0], [0, 0, 1.0] if abs(tangents[0][2]) < 0.9 else [1.0, 0, 0])
    normal /= np.linalg.norm(normal)
    rings = []
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for point, tangent in zip(path, tangents):
        normal = normal - (normal @ tangent) * tangent
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)
        rings.append(point + radius * (np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * binormal))
    vertices = np.concatenate(rings + [path[:1], path[-1:]])
    faces = []
    for ring in range(len(path) - 1):
        for k in range(sides):
            a, b = ring * sides + k, ring * sides + (k + 1) % sides
            faces += [[a, b, b + sides], [a, b + sides, a + sides]]
    startCap, endCap = len(path) * sides, len(path) * sides + 1
    last = (len(path) - 1) * sides
    for k in range(sides):
        faces += [[startCap, (k + 1) % sides, k], [endCap, last + k, last + (k + 1) % sides]]
    return vertices, np.array(faces, np.int64)


# Generators sometimes leave a ghost frame on a head made from a painted-out photo: thin sheets proud of the face. The flagged
# vertices (and one ring around them) are moved onto the membrane their surroundings span, which lays the sheets flat on the face
def flattenGhostFrame(positions: np.ndarray, faces: np.ndarray, flagged: np.ndarray, rings: int = 2) -> np.ndarray:
    import scipy.sparse as sparse

    from yor.reconstruction.texture import harmonicFill

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(positions),) * 2).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64)
    grown = flagged.copy()
    for _ in range(rings):
        grown |= (adjacency @ grown.astype(np.float64)) > 0
    laplacian = (sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency).tocsr()
    return harmonicFill(laplacian, positions.astype(np.float64), ~grown)


# The ghost frame's sheets are thin where a face never is: a ray into the surface along the inward normal leaves it again within
# a few millimetres. Only the height band of the photo's frame is searched, so thin ears and collars below or above are untouched.
def ghostFrameVertices(positions: np.ndarray, faces: np.ndarray, camera: PhotoCamera, frameFront: np.ndarray, faceWidth: float, maxThickness: float = 0.025) -> np.ndarray:
    import open3d as o3d

    from yor.reconstruction.texture import smoothVertexNormals

    normals = smoothVertexNormals(positions, faces, rounds=0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(positions.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    rays = np.concatenate([positions - 1e-4 * normals, -normals], axis=1).astype(np.float32)
    thickness = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    _, rows, _ = camera.project(positions)
    frameRows = np.nonzero(frameFront.any(1))[0]
    margin = 0.25 * (frameRows.max() - frameRows.min())
    band = (rows > frameRows.min() - margin) & (rows < frameRows.max() + margin)
    return (thickness < maxThickness * faceWidth) & band
