import cv2
import numpy as np

from yor.models.adapters.mediapipeFace import faceOvalIds
from yor.reconstruction.semantics import frameFromRims, leftEyeRing, lowerRimScores, rightEyeRing, rimContours


# A flat skin-coloured face with landmark outlines for the oval and both eyes, optionally wearing a dark rim around each eye
def syntheticFace(withRims: bool) -> tuple[np.ndarray, np.ndarray]:
    image = np.full((400, 400, 3), (190, 150, 120), np.uint8)
    landmarks = np.zeros((478, 2))
    angles = np.linspace(0, 2 * np.pi, len(faceOvalIds), endpoint=False)
    landmarks[faceOvalIds] = np.stack([200 + 130 * np.cos(angles), 210 + 170 * np.sin(angles)], axis=1)
    for ring, centreX in ((leftEyeRing, 145), (rightEyeRing, 255)):
        angles = np.linspace(0, 2 * np.pi, len(ring), endpoint=False)
        landmarks[ring] = np.stack([centreX + 22 * np.cos(angles), 170 + 9 * np.sin(angles)], axis=1)
        cv2.ellipse(image, (centreX, 170), (22, 9), 0, 0, 360, (60, 40, 30), -1)
        if withRims:
            cv2.ellipse(image, (centreX, 170), (44, 34), 0, 0, 360, (20, 20, 20), 4)
    return image, landmarks


def test_lower_rim_score_separates_glasses_from_bare_eyes():
    withGlasses = lowerRimScores(*syntheticFace(True))
    bare = lowerRimScores(*syntheticFace(False))
    assert min(withGlasses) > 0.45 > max(bare)


def test_rim_tracing_recovers_each_lens_outline_and_its_width():
    image, landmarks = syntheticFace(True)
    rims = rimContours(image, landmarks)
    for rim, centreX in zip(rims, (145, 255)):
        offsets = rim["contour"] - [centreX, 170]
        # The drawn rim is an ellipse with semi-axes 44 x 34 and a 4 px stroke
        expected = 1 / np.sqrt((np.cos(rim["angles"]) / 44) ** 2 + (np.sin(rim["angles"]) / 34) ** 2)
        assert np.abs(np.hypot(*offsets.T) - expected).max() < 4
        assert 2 <= rim["thicknessPx"] <= 9
    frame, info = frameFromRims(image, landmarks, rims)
    drawn = np.zeros(frame.shape, np.uint8)
    for centreX in (145, 255):
        cv2.ellipse(drawn, (centreX, 170), (44, 34), 0, 0, 360, 1, 4)
    overlap = (frame & drawn.astype(bool)).sum() / drawn.sum()
    assert overlap > 0.7
    assert info["lenses"].sum() > 2 * 0.8 * np.pi * 40 * 30
