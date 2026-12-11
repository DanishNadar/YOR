from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yor.core.cameras import CameraPose, Intrinsics


@dataclass
class MarkerDetection:
    markerId: int
    corners: np.ndarray
    decisionMargin: float
    hamming: int
    detector: str


def detectAprilTags(image: np.ndarray, family: str = "tag36h11", quadDecimate: float = 1.0) -> list[MarkerDetection]:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    try:
        from pupil_apriltags import Detector
    except ImportError:
        return detectWithOpenCv(gray)
    detector = Detector(families=family, quad_decimate=quadDecimate, refine_edges=1)
    detections = []
    for result in detector.detect(gray):
        # pupil-apriltags returns corners counter-clockwise from bottom-left in image coords; reorder to TL, TR, BR, BL
        corners = np.asarray(result.corners, dtype=np.float64)
        detections.append(MarkerDetection(int(result.tag_id), reorderCorners(corners), float(result.decision_margin), int(result.hamming), "apriltag"))
    return detections


def detectWithOpenCv(gray: np.ndarray) -> list[MarkerDetection]:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    if ids is None:
        return []
    return [MarkerDetection(int(i), c.reshape(4, 2).astype(np.float64), float("nan"), 0, "opencv-aruco") for c, i in zip(corners, ids.ravel())]


# Canonical order: start at the corner closest to the image top-left, proceed clockwise in image space
def reorderCorners(corners: np.ndarray) -> np.ndarray:
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    ordered = corners[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


# Per-marker camera pose from one view (IPPE for planar squares)
def markerPose(detection: MarkerDetection, sizeMm: float, intrinsics: Intrinsics, distortion: np.ndarray | None = None) -> tuple[CameraPose, float]:
    half = sizeMm / 2
    # IPPE_SQUARE requires this exact order (marker y axis up), matching image TL, TR, BR, BL
    objectPoints = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(objectPoints, detection.corners, intrinsics.matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError(f"solvePnP failed for marker {detection.markerId}")
    projected, _ = cv2.projectPoints(objectPoints, rvec, tvec, intrinsics.matrix, distortion)
    residual = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - detection.corners) ** 2, axis=1))))
    return CameraPose(cv2.Rodrigues(rvec)[0], tvec.ravel()), residual
