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


# Without face parsing: landmarks place where a frame would be, and a frame must ring both eyes to count
def ruleGlasses(imageRgb: np.ndarray, landmarksPx: np.ndarray, foreground: np.ndarray, minScore: float = 0.45) -> dict:
    from yor.reconstruction.semantics import eyeOpenings, glassesRegionFromLandmarks, lowerRimScores, ruleClasses

    # Lashes and pupils are thin and dark too; the landmark region has no lens boundary to keep them out, so the eyes are cut
    region = glassesRegionFromLandmarks(imageRgb.shape[:2], landmarksPx)
    split = frameInRegion(imageRgb, region, outerRing=False)
    split["frame"] &= ~eyeOpenings(imageRgb.shape[:2], landmarksPx)
    split["framePixels"] = int(split["frame"].sum())
    scores = lowerRimScores(imageRgb, landmarksPx)
    found = min(scores) >= minScore
    classes, info = ruleClasses(imageRgb, foreground, landmarksPx, region if found else None)
    result = {"found": found, "classes": classes, "classSource": info, "lowerRimScores": [round(v, 3) for v in scores]}
    if found:
        result.update({"glasses": region.astype(np.float32), **split})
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
    scale = max(imageRgb.shape[:2]) / 1024
    grown = cv2.dilate(frame.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(2 * scale)))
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
