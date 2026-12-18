from __future__ import annotations

import cv2
import numpy as np

from yor.models.adapters.faceParsing import labels
from yor.models.adapters.mediapipeFace import faceOvalIds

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
