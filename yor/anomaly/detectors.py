from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.ensemble import IsolationForest

from yor.anomaly.features import FrameFeatureTable, conditionOnViewpoint, robustStandardize


@dataclass
class AnomalyResult:
    method: str
    scores: np.ndarray
    reasons: list[list[str]] = field(default_factory=list)
    hardReject: np.ndarray | None = None
    columns: list[str] = field(default_factory=list)


class AnomalyDetector(Protocol):
    name: str

    def score(self, table: FrameFeatureTable) -> AnomalyResult: ...


@dataclass
class HeuristicConfig:
    blurRelative: float = 0.35
    blurHardRelative: float = 0.12
    underexposedFraction: float = 0.4
    overexposedFraction: float = 0.3
    hardExposureFraction: float = 0.85
    minContrast: float = 0.03
    blockiness: float = 1.6
    reprojectionErrorPx: float = 4.0
    minInlierRatio: float = 0.25
    duplicateHamming: int = 2


# Deterministic rules with human-readable explanations; scores are summed violation magnitudes
class HeuristicDetector:
    name = "heuristic"

    def __init__(self, config: HeuristicConfig | None = None, perceptualHashes: list[np.ndarray] | None = None):
        self.config = config or HeuristicConfig()
        self.perceptualHashes = perceptualHashes

    def score(self, table: FrameFeatureTable) -> AnomalyResult:
        c = self.config
        count = len(table.frameIds)
        scores = np.zeros(count)
        hard = np.zeros(count, dtype=bool)
        reasons: list[list[str]] = [[] for _ in range(count)]
        sharpness = np.expm1(table.column("logSharpness"))
        referenceSharpness = np.nanmedian(sharpness) if np.isfinite(sharpness).any() else np.nan
        for i in range(count):
            if np.isfinite(sharpness[i]) and referenceSharpness > 0:
                relative = sharpness[i] / referenceSharpness
                if relative < c.blurRelative:
                    scores[i] += (c.blurRelative - relative) / c.blurRelative * 3
                    reasons[i].append(f"blur: sharpness {relative:.2f}x sequence median")
                if relative < c.blurHardRelative:
                    hard[i] = True
            under, over = table.column("underexposed")[i], table.column("overexposed")[i]
            if under > c.underexposedFraction:
                scores[i] += 2 * under
                reasons[i].append(f"underexposed: {under:.0%} of pixels near black")
            if over > c.overexposedFraction:
                scores[i] += 2 * over
                reasons[i].append(f"overexposed: {over:.0%} of pixels clipped")
            if max(under, over) > c.hardExposureFraction:
                hard[i] = True
            contrast = table.column("contrast")[i]
            if contrast < c.minContrast:
                scores[i] += 2
                hard[i] = True
                reasons[i].append(f"no usable contrast ({contrast:.3f})")
            blockiness = table.column("blockiness")[i]
            if blockiness > c.blockiness:
                scores[i] += blockiness - c.blockiness
                reasons[i].append(f"compression blocking {blockiness:.2f}")
            reprojection = table.column("reprojectionError")[i]
            if np.isfinite(reprojection) and reprojection > c.reprojectionErrorPx:
                scores[i] += reprojection / c.reprojectionErrorPx
                reasons[i].append(f"reprojection error {reprojection:.1f}px")
            inliers = table.column("inlierRatio")[i]
            if np.isfinite(inliers) and inliers < c.minInlierRatio:
                scores[i] += 2 * (c.minInlierRatio - inliers) / c.minInlierRatio
                reasons[i].append(f"low correspondence inlier ratio {inliers:.2f}")
        if self.perceptualHashes is not None:
            for i in range(1, count):
                distance = int(np.count_nonzero(self.perceptualHashes[i] != self.perceptualHashes[i - 1]))
                if distance <= c.duplicateHamming:
                    scores[i] += 1
                    reasons[i].append(f"near-duplicate of previous frame (hash distance {distance})")
        return AnomalyResult(self.name, scores, reasons, hard)


class MahalanobisDetector:
    name = "mahalanobis"

    def __init__(self, robust: bool = True, viewpointConditioned: bool = True, seed: int = 0):
        self.robust = robust
        self.viewpointConditioned = viewpointConditioned
        self.seed = seed
        self.mean: np.ndarray | None = None
        self.precision: np.ndarray | None = None
        self.columns: list[str] = []

    def fit(self, matrix: np.ndarray) -> None:
        if matrix.shape[0] > matrix.shape[1] * 2 + 2 and self.robust:
            estimator = MinCovDet(random_state=self.seed, support_fraction=0.75).fit(matrix)
        else:
            estimator = LedoitWolf().fit(matrix)
        self.mean = estimator.location_
        self.precision = np.linalg.pinv(estimator.covariance_)

    # A_t = sqrt((z_t - μ)ᵀ Σ⁻¹ (z_t - μ))
    def distances(self, matrix: np.ndarray) -> np.ndarray:
        centered = matrix - self.mean
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", centered, self.precision, centered), 0.0))

    def prepare(self, table: FrameFeatureTable) -> np.ndarray:
        self.columns = [c for c in table.observedColumns() if c != "viewpointDeltaDeg"]
        matrix = table.matrix(self.columns)
        if self.viewpointConditioned and "viewpointDeltaDeg" in table.names:
            matrix = conditionOnViewpoint(matrix, table.column("viewpointDeltaDeg"))
        return robustStandardize(matrix)

    def score(self, table: FrameFeatureTable) -> AnomalyResult:
        matrix = self.prepare(table)
        if matrix.shape[1] == 0 or matrix.shape[0] < 3:
            return AnomalyResult(self.name, np.zeros(len(table.frameIds)), columns=self.columns)
        self.fit(matrix)
        scores = self.distances(matrix)
        reasons = []
        for row in matrix:
            top = np.argsort(-np.abs(row))[:2]
            reasons.append([f"{self.columns[j]} deviates {row[j]:+.1f} robust σ" for j in top if abs(row[j]) > 3])
        return AnomalyResult(self.name, scores, reasons, columns=self.columns)


class IsolationForestDetector:
    name = "isolationForest"

    def __init__(self, seed: int = 0, estimators: int = 200, viewpointConditioned: bool = True):
        self.seed = seed
        self.estimators = estimators
        self.viewpointConditioned = viewpointConditioned

    def score(self, table: FrameFeatureTable) -> AnomalyResult:
        columns = [c for c in table.observedColumns() if c != "viewpointDeltaDeg"]
        matrix = table.matrix(columns)
        if matrix.shape[1] == 0 or matrix.shape[0] < 8:
            return AnomalyResult(self.name, np.zeros(len(table.frameIds)), columns=columns)
        if self.viewpointConditioned:
            matrix = conditionOnViewpoint(matrix, table.column("viewpointDeltaDeg"))
        matrix = robustStandardize(matrix)
        forest = IsolationForest(n_estimators=self.estimators, random_state=self.seed, contamination="auto").fit(matrix)
        # score_samples is higher for normal points; shift so typical frames sit near 0
        raw = -forest.score_samples(matrix)
        return AnomalyResult(self.name, np.maximum(0.0, (raw - np.median(raw)) / (np.std(raw) + 1e-9)), [[] for _ in table.frameIds], columns=columns)


# Rank-normalizes each detector to [0, 1] so heterogeneous scores can be combined
def combineScores(results: list[AnomalyResult], weights: dict[str, float] | None = None) -> np.ndarray:
    if not results:
        raise ValueError("no detector results to combine")
    combined = np.zeros_like(results[0].scores, dtype=np.float64)
    total = 0.0
    for result in results:
        weight = (weights or {}).get(result.method, 1.0)
        scores = result.scores
        spread = np.percentile(scores, 95) - np.percentile(scores, 50)
        normalized = np.clip((scores - np.percentile(scores, 50)) / (spread + 1e-9), 0, None) if spread > 1e-9 else np.zeros_like(scores)
        combined += weight * normalized
        total += weight
    return combined / max(total, 1e-9)
