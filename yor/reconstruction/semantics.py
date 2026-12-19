from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from yor.models.adapters.faceParsing import labels
from yor.models.adapters.mediapipeFace import faceOvalIds
from yor.reconstruction.texture import sampleImage

# Rule-based face classes for when the (non-commercial) face-parsing model is not enabled. MediaPipe landmarks place the
# face; the photo's own skin colour, measured inside the face, separates ears and neck from hair and clothing around it.

leftEyeRing = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
rightEyeRing = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
browIds = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
lipIds = [61, 291, 0, 17, 13, 14, 78, 308]
# Closed outlines: each brow is its upper edge then its lower edge reversed; the lips are the outer lip contour
leftBrowOutline = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
rightBrowOutline = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
lipOutline = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]


def labelId(name: str) -> int:
    return labels.index(name)


# Lab-space skin model from the face's cheeks and forehead (eyes, brows, lips and glasses masked out)
def skinModel(lab: np.ndarray, faceMask: np.ndarray, exclude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = lab[faceMask & ~exclude].reshape(-1, 3).astype(np.float64)
    chroma = samples[:, 1:]
    centre = np.median(chroma, axis=0)
    # Robust covariance: the central 80 % of the chroma distances, so stubble and shadow do not widen the model
    distance = np.linalg.norm(chroma - centre, axis=1)
    core = chroma[distance <= np.percentile(distance, 80)]
    covariance = np.cov(core.T) + np.eye(2) * 4.0
    return centre, np.linalg.inv(covariance)


def skinDistance(lab: np.ndarray, centre: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    offset = lab[..., 1:].astype(np.float64) - centre
    return np.sqrt(np.einsum("...i,ij,...j->...", offset, inverse, offset))


# Class map with face-parsing ids (0 background, skin, ears and neck as skin-like, hair, cloth) over the whole photo
def ruleClasses(imageRgb: np.ndarray, foreground: np.ndarray, landmarksPx: np.ndarray, glassesRegion: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    height, width = imageRgb.shape[:2]
    lab = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2LAB)
    oval = np.zeros((height, width), np.uint8)
    cv2.fillPoly(oval, [landmarksPx[faceOvalIds].round().astype(np.int32)], 1)
    oval = oval.astype(bool)
    faceWidth = float(np.ptp(landmarksPx[faceOvalIds, 0]))
    faceHeight = float(np.ptp(landmarksPx[faceOvalIds, 1]))
    exclude = np.zeros((height, width), np.uint8)
    for ids in (leftEyeRing, rightEyeRing, lipIds):
        cv2.fillPoly(exclude, [cv2.convexHull(landmarksPx[ids].round().astype(np.int32))], 1)
    exclude = cv2.dilate(exclude, np.ones((3, 3), np.uint8), iterations=max(1, round(0.04 * faceWidth))).astype(bool)
    for point in landmarksPx[browIds]:
        cv2.circle(exclude.view(np.uint8), tuple(point.round().astype(int)), max(2, round(0.05 * faceWidth)), 1, -1)
    if glassesRegion is not None:
        exclude |= glassesRegion
    centre, inverse = skinModel(lab, cv2.erode(oval.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), exclude)
    distance = skinDistance(lab, centre, inverse)
    # Skin-like: chroma close to the face's, and not far darker than the face's own shadows (dark hair can share skin's hue)
    faceL = lab[..., 0][oval & ~exclude].astype(np.float64)
    skinLike = (distance < 3.0) & (lab[..., 0] >= np.percentile(faceL, 3) - 10)
    skinLike = cv2.morphologyEx(skinLike.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)

    rows = np.arange(height)[:, None]
    columns = np.arange(width)[None, :]
    chinY = float(landmarksPx[152, 1])
    centreX = float(landmarksPx[faceOvalIds, 0].mean())
    # Above the chin and within a head's width of the face, whatever is not skin is hair; below it, a skin-like column is neck
    headZone = (rows < chinY) & (np.abs(columns - centreX) < 0.95 * faceWidth)
    neckZone = (rows >= chinY - 0.05 * faceHeight) & (rows < chinY + 0.6 * faceHeight) & (np.abs(columns - centreX) < 0.45 * faceWidth)
    classes = np.zeros((height, width), np.int8)
    classes[foreground] = labelId("cloth")
    # Above the brows, beside or over the face, is hair whatever its colour: under coloured light hair and skin share a hue, and
    # a bald crown labelled hair still carries its own (skin) colours into the unseen back of the head
    browY = float(landmarksPx[browIds, 1].mean())
    classes[foreground & headZone & ~skinLike] = labelId("hair")
    classes[foreground & headZone & skinLike & (rows >= browY)] = labelId("skin")
    classes[foreground & headZone & (rows < browY)] = labelId("hair")
    # Below the nose, dark hair on the face is a beard or stubble: skin underneath, and it must not carry hair down the jaw
    # and over the unseen cheek
    noseY = float(landmarksPx[2, 1])
    jaw = np.abs(columns - centreX) < 0.62 * faceWidth
    classes[foreground & headZone & jaw & (rows > noseY) & (classes == labelId("hair"))] = labelId("skin")
    # Neck is skin-like and joined to the face; a skin-tinted shirt lower down is not
    candidates = (foreground & neckZone & skinLike & ~oval).astype(np.uint8)
    count, components = cv2.connectedComponents(candidates)
    touching = np.unique(components[cv2.dilate(oval.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (candidates > 0)])
    classes[np.isin(components, touching[touching > 0])] = labelId("neck")
    classes[oval & foreground] = labelId("skin")
    # Small islands (a skin-coloured fleck in hair, a dark fleck on a cheek) follow their surroundings
    classes = cv2.medianBlur(classes.astype(np.uint8), 2 * max(1, round(0.01 * faceWidth)) + 1).astype(np.int8)
    classes[~foreground] = 0
    if glassesRegion is not None:
        classes[glassesRegion & foreground] = labelId("eye_g")
    # Eyes, brows and lips from their landmark outlines; they name parts (selectable components) and lend no fill colour
    for outline, name in ((leftEyeRing, "l_eye"), (rightEyeRing, "r_eye"), (leftBrowOutline, "l_brow"), (rightBrowOutline, "r_brow"), (lipOutline, "u_lip")):
        part = np.zeros((height, width), np.uint8)
        cv2.fillPoly(part, [landmarksPx[outline].round().astype(np.int32)], 1)
        classes[part.astype(bool) & foreground] = labelId(name)
    info = {"source": "rules", "skinChroma": centre.round(2).tolist(), "faceWidthPx": round(faceWidth, 1),
            "fractions": {name: round(float((classes == labelId(name)).sum() / max(1, foreground.sum())), 4) for name in ("skin", "hair", "neck", "cloth", "eye_g", "l_eye", "l_brow", "u_lip")}}
    return classes, info


def eyeOpenings(shape: tuple[int, int], landmarksPx: np.ndarray) -> np.ndarray:
    openings = np.zeros(shape, np.uint8)
    for ring in (leftEyeRing, rightEyeRing):
        cv2.fillPoly(openings, [cv2.convexHull(landmarksPx[ring].round().astype(np.int32))], 1)
    eyeWidth = float(np.ptp(landmarksPx[leftEyeRing, 0]))
    return cv2.dilate(openings, np.ones((3, 3), np.uint8), iterations=max(1, round(0.08 * eyeWidth))).astype(bool)


# Where eyeglasses would sit: an ellipse around each eye reaching brow and cheekbone, the bridge, and temples to the face edge
def glassesRegionFromLandmarks(shape: tuple[int, int], landmarksPx: np.ndarray) -> np.ndarray:
    region = np.zeros(shape, np.uint8)
    centres = []
    for ring, outer in ((leftEyeRing, 33), (rightEyeRing, 263)):
        points = landmarksPx[ring]
        centre = points.mean(0)
        eyeWidth = float(np.ptp(points[:, 0]))
        centres.append((centre, eyeWidth))
        cv2.ellipse(region, tuple(centre.round().astype(int)), (int(round(1.05 * eyeWidth)), int(round(0.85 * eyeWidth))), 0, 0, 360, 1, -1)
    (left, leftWidth), (right, rightWidth) = centres
    thickness = max(2, round(0.35 * min(leftWidth, rightWidth)))
    cv2.line(region, tuple(left.round().astype(int)), tuple(right.round().astype(int)), 1, thickness)
    for centre, edgeId in ((left, 234), (right, 454)):
        cv2.line(region, tuple(centre.round().astype(int)), tuple(landmarksPx[edgeId].round().astype(int)), 1, thickness)
    return region.astype(bool)


# Each lens rim as a closed contour: along rays from the eye centre the rim is the strongest thin dark structure, and dynamic
# programming over the ray angles picks the radius per angle that maximises that response while moving little between rays.
# The smoothness ties brows and eyelid creases (strong but local) to the continuous loop that only a rim makes.
def rimContours(imageRgb: np.ndarray, landmarksPx: np.ndarray, angleCount: int = 120, radiusCount: int = 64, maxStep: int = 3) -> list[dict]:
    luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    oval = np.zeros(luminance.shape, np.uint8)
    cv2.fillPoly(oval, [landmarksPx[faceOvalIds].round().astype(np.int32)], 1)
    faceLuminance = max(float(np.median(luminance[oval.astype(bool)])), 1.0)
    openings = eyeOpenings(luminance.shape, landmarksPx)
    height, width = luminance.shape
    rims = []
    for ring in (leftEyeRing, rightEyeRing):
        points = landmarksPx[ring]
        centre = points.mean(0)
        eyeWidth = float(np.ptp(points[:, 0]))
        reach = 1.9 * eyeWidth
        x0, y0 = int(max(0, centre[0] - reach - eyeWidth)), int(max(0, centre[1] - reach - eyeWidth))
        x1, y1 = int(min(width, centre[0] + reach + eyeWidth)), int(min(height, centre[1] + reach + eyeWidth))
        crop = luminance[y0:y1, x0:x1]
        kernel = int(2 * round(0.15 * eyeWidth) + 1)
        blackHat = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))) / faceLuminance
        darkness = np.clip((faceLuminance - crop) / faceLuminance, 0, 1)
        response = blackHat * (0.5 + darkness)
        response[openings[y0:y1, x0:x1]] = 0
        angles = np.linspace(0, 2 * np.pi, angleCount, endpoint=False)
        radii = np.linspace(0.45, 1.8, radiusCount) * eyeWidth
        xs = centre[0] - x0 + radii[None, :] * np.cos(angles)[:, None]
        ys = centre[1] - y0 + radii[None, :] * np.sin(angles)[:, None]
        samples = sampleImage(response, xs.ravel() + 0.5, ys.ravel() + 0.5).reshape(angleCount, radiusCount)
        path = circularPath(samples, maxStep, penalty=0.15 * float(np.median(samples.max(1))))
        # A real rim is smooth: neighbouring rays agree to within a bin, so a light circular blur removes the steps
        radius = gaussian_filter1d(radii[path], 1.5, mode="wrap")
        ring = lambda r: np.stack([centre[0] + r * np.cos(angles), centre[1] + r * np.sin(angles)], axis=1)
        # Rim width: the run of strong response around each ray's chosen radius
        peaks = samples[np.arange(angleCount), path]
        strong = samples >= 0.5 * peaks[:, None]
        widths = []
        for index in range(angleCount):
            low = high = path[index]
            while low > 0 and strong[index, low - 1]:
                low -= 1
            while high < radiusCount - 1 and strong[index, high + 1]:
                high += 1
            widths.append((high - low + 1) * (radii[1] - radii[0]))
        # Rims are often thicker along the top: width varies with angle, smoothed so one bright reflection does not notch it
        widths = gaussian_filter1d(median_filter(np.array(widths), 9, mode="wrap"), 3, mode="wrap")
        onPath = float(peaks.mean())
        rims.append({"centre": centre, "eyeWidth": eyeWidth, "angles": angles, "radius": radius, "contour": ring(radius), "inner": ring(radius - widths / 2), "outer": ring(radius + widths / 2),
                     "thicknessPx": float(np.median(widths)),
                     "confidence": round(onPath / max(float(np.median(samples)), 1e-6), 2)})
    return rims


# Highest-response closed path through an angle x radius grid, moving at most maxStep radius bins between angles
def circularPath(samples: np.ndarray, maxStep: int, penalty: float) -> np.ndarray:
    count, bins = samples.shape
    tiled = np.concatenate([samples] * 3)
    score = tiled[0].copy()
    back = np.zeros((len(tiled), bins), np.int64)
    steps = np.arange(-maxStep, maxStep + 1)
    for index in range(1, len(tiled)):
        candidates = np.full((len(steps), bins), -np.inf)
        for k, step in enumerate(steps):
            shifted = np.full(bins, -np.inf)
            if step >= 0:
                shifted[step:] = score[:bins - step] if step else score
            else:
                shifted[:step] = score[-step:]
            candidates[k] = shifted - penalty * abs(step)
        choice = candidates.argmax(0)
        back[index] = np.arange(bins) - steps[choice]
        score = candidates[choice, np.arange(bins)] + tiled[index]
    path = np.zeros(len(tiled), np.int64)
    path[-1] = int(score.argmax())
    for index in range(len(tiled) - 1, 0, -1):
        path[index - 1] = back[index, path[index]]
    # The middle lap has settled from both ends, so it closes on itself
    return path[count:2 * count]


# Frame mask from the two rims: each rim drawn at its measured width, a bridge between them, and the temples running to the
# ears where the photo shows them dark. Its size is the photo's by construction.
def frameFromRims(imageRgb: np.ndarray, landmarksPx: np.ndarray, rims: list[dict]) -> tuple[np.ndarray, dict]:
    height, width = imageRgb.shape[:2]
    thickness = max(2, int(round(np.median([rim["thicknessPx"] for rim in rims]))))
    frame = np.zeros((height, width), np.uint8)
    for rim in rims:
        band = np.zeros((height, width), np.uint8)
        cv2.fillPoly(band, [rim["outer"].round().astype(np.int32)], 1)
        cv2.fillPoly(band, [rim["inner"].round().astype(np.int32)], 0)
        frame |= band
    left, right = rims
    direction = right["centre"] - left["centre"]
    towards = np.arctan2(direction[1], direction[0])

    def rimPoint(rim: dict, angle: float) -> np.ndarray:
        index = int(np.argmin(np.abs(np.angle(np.exp(1j * (rim["angles"] - angle))))))
        return rim["contour"][index]

    # Image y runs down, so "up" is a negative angle offset
    bridge = (rimPoint(left, towards - np.radians(25)), rimPoint(right, towards + np.pi + np.radians(25)))
    cv2.line(frame, tuple(bridge[0].round().astype(int)), tuple(bridge[1].round().astype(int)), 1, thickness)
    # Temples are often a lighter colour than the rims and lie on hair; what marks them is a thin structure darker than both sides
    luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * thickness + 1, 4 * thickness + 1))
    blackHat = cv2.morphologyEx(luminance, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    # In front of black hair a temple is lighter than its surroundings, so a thin line either way counts
    lineResponse = np.maximum(blackHat, cv2.morphologyEx(luminance, cv2.MORPH_TOPHAT, kernel).astype(np.float32))
    dark = lineResponse >= 0.35 * float(np.median(blackHat[frame.astype(bool)]))
    front = frame.astype(bool).copy()
    lenses = np.zeros((height, width), np.uint8)
    for rim in rims:
        cv2.fillPoly(lenses, [rim["inner"].round().astype(np.int32)], 1)
    temples = []
    length = 0.8 * float(np.linalg.norm(direction))
    rimContrast = float(np.median(blackHat[frame.astype(bool)]))
    for rim, outward, sign in ((left, towards + np.pi + np.radians(20), -1.0), (right, towards - np.radians(20), 1.0)):
        start = rimPoint(rim, outward)
        # The arm leaves the rim's outer top corner heading for the ear; of the directions within 20 degrees of level, take the
        # one along which the image is most consistently a thin line
        best, bestScore = None, -1.0
        for tilt in np.radians(np.arange(-20, 21, 4)):
            heading = np.array([sign * np.cos(tilt), np.sin(tilt)])
            steps = start + np.linspace(0.15, 1, 40)[:, None] * length * heading
            score = float(np.median(sampleImage(lineResponse, steps[:, 0] + 0.5, steps[:, 1] + 0.5)))
            if score > bestScore:
                best, bestScore = start + length * heading, score
        band = np.zeros((height, width), np.uint8)
        # A temple hidden behind the head or in dark hair leaves no line at all: then there is nothing to paint out
        if bestScore >= 0.25 * rimContrast:
            cv2.line(band, tuple(start.round().astype(int)), tuple(best.round().astype(int)), 1, 2 * thickness)
        piece = band.astype(bool) & dark & ~lenses.astype(bool)
        count, labelsImage = cv2.connectedComponents((piece | frame.astype(bool)).astype(np.uint8))
        joined = np.unique(labelsImage[frame.astype(bool)])
        piece &= np.isin(labelsImage, joined[joined > 0])
        frame[piece] = 1
        temples.append({"start": start.round(1).tolist(), "end": best.round(1).tolist(), "pixels": int(piece.sum()), "contrast": round(bestScore, 1)})
    frame = frame.astype(bool) & ~eyeOpenings((height, width), landmarksPx)
    lenses = np.zeros((height, width), np.uint8)
    for rim in rims:
        cv2.fillPoly(lenses, [rim["contour"].round().astype(np.int32)], 1)
    return frame, {"front": front & frame, "thicknessPx": thickness, "bridge": [p.round(1).tolist() for p in bridge], "temples": temples, "lensPixels": int(lenses.sum()), "lenses": lenses.astype(bool)}


# Eyeglasses score per eye: brows and lashes sit above or on the eye, so the lower rim decides. Along each ray below the eye
# (0.6 to 1.3 eye widths out) take the strongest thin dark structure, relative to the face's luminance; the median over rays
# is high only where a rim runs under the whole eye: 0.53-1.50 on three framed photos, 0.06-0.39 without a frame.
def lowerRimScores(imageRgb: np.ndarray, landmarksPx: np.ndarray, rays: int = 36) -> list[float]:
    luminance = cv2.cvtColor(imageRgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    oval = np.zeros(luminance.shape, np.uint8)
    cv2.fillPoly(oval, [landmarksPx[faceOvalIds].round().astype(np.int32)], 1)
    faceLuminance = max(float(np.median(luminance[oval.astype(bool)])), 1.0)
    height, width = luminance.shape
    scores = []
    for ring in (leftEyeRing, rightEyeRing):
        points = landmarksPx[ring]
        centre = points.mean(0)
        eyeWidth = float(np.ptp(points[:, 0]))
        kernel = int(2 * round(0.12 * eyeWidth) + 1)
        blackHat = cv2.morphologyEx(luminance, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))
        angles = np.radians(np.linspace(30, 150, rays))
        radii = np.linspace(0.6, 1.3, 30) * eyeWidth
        xs = np.clip((centre[0] + radii[None, :] * np.cos(angles)[:, None]).astype(int), 0, width - 1)
        ys = np.clip((centre[1] + radii[None, :] * np.sin(angles)[:, None]).astype(int), 0, height - 1)
        scores.append(float(np.median(blackHat[ys, xs].max(1)) / faceLuminance))
    return scores
