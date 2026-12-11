from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yor.core.cameras import CameraPose, Intrinsics, projectPoints


@dataclass
class ScaleEstimate:
    scale: float
    relativeUncertainty: float
    samples: int
    source: str
    perSample: list[float] = field(default_factory=list)
    residualsPx: dict[int, float] = field(default_factory=dict)

    @property
    def isReliable(self) -> bool:
        return self.samples >= 3 and self.relativeUncertainty < 0.02


# Linear multi-view triangulation (DLT) of one point from ≥2 calibrated views
def triangulatePoint(pixels: list[np.ndarray], intrinsics: list[Intrinsics], poses: list[CameraPose]) -> np.ndarray:
    rows = []
    for pixel, k, pose in zip(pixels, intrinsics, poses):
        projection = k.matrix @ np.hstack([pose.rotation, pose.translation[:, None]])
        rows.append(pixel[0] * projection[2] - projection[0])
        rows.append(pixel[1] * projection[2] - projection[1])
    _, _, vt = np.linalg.svd(np.array(rows))
    homogeneous = vt[-1]
    return homogeneous[:3] / homogeneous[3]


# s = d_physical / ||F_a − F_b||
def scaleFromDistance(pointA: np.ndarray, pointB: np.ndarray, physicalDistance: float) -> float:
    reconstructed = float(np.linalg.norm(pointA - pointB))
    if reconstructed <= 0:
        raise ValueError("reference points coincide")
    return physicalDistance / reconstructed


# Triangulates every marker corner seen in ≥2 views, then uses all four edges and both diagonals per marker
def scaleFromMarkers(observations: dict[int, list[tuple[int, np.ndarray]]], markerSizes: dict[int, float], intrinsics: dict[int, Intrinsics], poses: dict[int, CameraPose]) -> ScaleEstimate:
    samples: list[float] = []
    residuals: dict[int, float] = {}
    for markerId, views in observations.items():
        usable = [(imageId, corners) for imageId, corners in views if imageId in poses]
        if len(usable) < 2 or markerId not in markerSizes:
            continue
        corners3d = np.array([triangulatePoint([c[k] for _, c in usable], [intrinsics[i] for i, _ in usable], [poses[i] for i, _ in usable]) for k in range(4)])
        errors = []
        for imageId, corners in usable:
            projected, _ = projectPoints(intrinsics[imageId], poses[imageId], corners3d)
            errors.append(np.linalg.norm(projected - corners, axis=1))
        residuals[markerId] = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
        size = markerSizes[markerId]
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            samples.append(scaleFromDistance(corners3d[a], corners3d[b], size))
        for a, b in [(0, 2), (1, 3)]:
            samples.append(scaleFromDistance(corners3d[a], corners3d[b], size * np.sqrt(2)))
    if not samples:
        raise ValueError("no marker was observed in two or more registered views")
    values = np.array(samples)
    median = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - median)))
    return ScaleEstimate(median, mad / median / np.sqrt(len(values)) if median else float("inf"), len(values), "fiducial", values.tolist(), residuals)


def scaleFromKnownReference(pointA: np.ndarray, pointB: np.ndarray, physicalDistance: float, pointUncertainty: float = 0.0) -> ScaleEstimate:
    scale = scaleFromDistance(pointA, pointB, physicalDistance)
    length = float(np.linalg.norm(pointA - pointB))
    relative = np.sqrt(2) * pointUncertainty / length if length else float("inf")
    return ScaleEstimate(scale, relative, 1, "known-reference", [scale])
