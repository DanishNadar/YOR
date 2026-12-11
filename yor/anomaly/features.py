from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yor.anomaly.quality import qualityFeatureNames

# Feature groups composing z_t; missing groups stay NaN and are imputed per column
semanticFeatureNames = ["landmarkResidual", "landmarkVisibility", "expressionChange"]
fiducialFeatureNames = ["fiducialResidual", "fiducialCount"]
geometricFeatureNames = ["reprojectionError", "inlierRatio", "depthInconsistency"]
motionFeatureNames = ["photometricChange", "flowMagnitude", "viewpointDeltaDeg"]
frameFeatureNames = qualityFeatureNames + semanticFeatureNames + fiducialFeatureNames + geometricFeatureNames + motionFeatureNames


@dataclass
class FrameFeatureTable:
    frameIds: list[str]
    values: np.ndarray
    names: list[str] = field(default_factory=lambda: list(frameFeatureNames))

    @classmethod
    def empty(cls, frameIds: list[str]) -> FrameFeatureTable:
        return cls(list(frameIds), np.full((len(frameIds), len(frameFeatureNames)), np.nan))

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.names.index(name)]

    def setColumn(self, name: str, values: np.ndarray) -> None:
        self.values[:, self.names.index(name)] = values

    def observedColumns(self, minFraction: float = 0.5) -> list[str]:
        finite = np.isfinite(self.values).mean(axis=0)
        variable = np.nanstd(np.where(np.isfinite(self.values), self.values, np.nan), axis=0) > 1e-9
        return [n for n, f, v in zip(self.names, finite, variable) if f >= minFraction and v]

    def matrix(self, columns: list[str] | None = None) -> np.ndarray:
        columns = columns or self.observedColumns()
        data = np.stack([self.column(c) for c in columns], axis=1) if columns else np.zeros((len(self.frameIds), 0))
        medians = np.nanmedian(np.where(np.isfinite(data), data, np.nan), axis=0) if data.size else np.zeros(0)
        return np.where(np.isfinite(data), data, medians)


# Removes the part of each feature explained by expected viewpoint change, so novel views are not flagged
def conditionOnViewpoint(features: np.ndarray, viewpointDelta: np.ndarray) -> np.ndarray:
    if viewpointDelta is None or not np.isfinite(viewpointDelta).any():
        return features
    delta = np.where(np.isfinite(viewpointDelta), viewpointDelta, np.nanmedian(viewpointDelta))
    design = np.stack([np.ones_like(delta), delta], axis=1)
    conditioned = features.copy()
    for column in range(features.shape[1]):
        target = features[:, column]
        # Huber-style iteratively reweighted least squares to resist the anomalies themselves
        weights = np.ones_like(target)
        coefficients = np.zeros(2)
        for _ in range(10):
            weighted = design * weights[:, None]
            coefficients, *_ = np.linalg.lstsq(weighted.T @ design, weighted.T @ target, rcond=None)
            residual = target - design @ coefficients
            scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-9
            weights = np.minimum(1.0, 1.345 * scale / (np.abs(residual) + 1e-12))
        conditioned[:, column] = target - coefficients[1] * delta
    return conditioned


def robustStandardize(matrix: np.ndarray) -> np.ndarray:
    median = np.median(matrix, axis=0)
    mad = 1.4826 * np.median(np.abs(matrix - median), axis=0)
    std = matrix.std(axis=0)
    scale = np.where(mad > 1e-9, mad, np.where(std > 1e-9, std, 1.0))
    return (matrix - median) / scale
