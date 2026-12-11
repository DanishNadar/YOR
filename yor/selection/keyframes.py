from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class KeyframeCandidates:
    frameIds: list[str]
    quality: np.ndarray
    anomaly: np.ndarray
    embeddings: np.ndarray
    cost: np.ndarray
    viewDirections: np.ndarray | None = None
    hardRejected: np.ndarray | None = None

    def __post_init__(self) -> None:
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.maximum(norms, 1e-9)
        if self.viewDirections is not None:
            self.viewDirections = self.viewDirections / np.maximum(np.linalg.norm(self.viewDirections, axis=1, keepdims=True), 1e-9)


@dataclass
class SelectionConfig:
    mode: str = "adaptive"
    count: int | None = None
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    delta: float = 1.0
    eta: float = 1.0
    costWeight: float = 0.0
    minUtility: float = 0.05
    minCount: int = 8
    maxCount: int | None = None
    coverageBins: int = 256
    coverageAngleDeg: float = 12.0
    gainSaturationDeg: float = 20.0
    seed: int = 0


@dataclass
class SelectionResult:
    selectedIndices: list[int]
    utilities: list[dict[str, float]]
    rejectedReasons: dict[int, str] = field(default_factory=dict)
    finalCoverage: float = 0.0


def fibonacciSphere(count: int) -> np.ndarray:
    indices = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * indices / count)
    theta = np.pi * (1 + 5**0.5) * indices
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


# Downsampled, zero-mean grayscale thumbnail used for perceptual similarity and novelty
def imageEmbedding(image: np.ndarray, size: int = 24) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-9)


# Greedy maximization of U_t = αQ_t + βC_t + γG_t − δA_t − ηR_t with marginal coverage/gain/redundancy w.r.t. the selected set
def selectKeyframes(candidates: KeyframeCandidates, config: SelectionConfig) -> SelectionResult:
    count = len(candidates.frameIds)
    if count == 0:
        return SelectionResult([], [])
    eligible = np.ones(count, dtype=bool) if candidates.hardRejected is None else ~candidates.hardRejected
    rejectedReasons = {int(i): "hard-rejected by anomaly detection" for i in np.flatnonzero(~eligible)}
    usePoses = candidates.viewDirections is not None
    if usePoses:
        bins = fibonacciSphere(config.coverageBins)
        coverageMatrix = (candidates.viewDirections @ bins.T) > np.cos(np.deg2rad(config.coverageAngleDeg))
    else:
        coverageMatrix = None
    covered = np.zeros(config.coverageBins, dtype=bool)
    maxSimilarity = np.full(count, -1.0)
    minAngle = np.full(count, 180.0)
    selected: list[int] = []
    utilities: list[dict[str, float]] = []
    anomalyNorm = candidates.anomaly / (np.percentile(candidates.anomaly, 95) + 1e-9) if candidates.anomaly.max() > 0 else candidates.anomaly
    costNorm = candidates.cost / (np.median(candidates.cost) + 1e-9)
    targetCount = config.count if config.mode == "fixed" else None
    limit = min(count, targetCount or config.maxCount or count)
    available = eligible.copy()
    while len(selected) < limit and available.any():
        if usePoses:
            newBins = (coverageMatrix & ~covered).sum(axis=1)
            coverageGain = newBins / max(1, coverageMatrix.sum(axis=1).max())
            geometricGain = np.minimum(minAngle, config.gainSaturationDeg) / config.gainSaturationDeg
        else:
            novelty = 1.0 - np.clip(maxSimilarity, 0, 1) if selected else np.ones(count)
            coverageGain = novelty
            geometricGain = novelty
        redundancy = np.clip(maxSimilarity, 0, 1) if selected else np.zeros(count)
        utility = (config.alpha * candidates.quality + config.beta * coverageGain + config.gamma * geometricGain
                   - config.delta * anomalyNorm - config.eta * redundancy - config.costWeight * costNorm)
        utility = np.where(available, utility, -np.inf)
        best = int(np.argmax(utility))
        if targetCount is None and len(selected) >= min(config.minCount, count) and utility[best] < config.minUtility:
            break
        selected.append(best)
        available[best] = False
        utilities.append({
            "index": best, "utility": float(utility[best]), "quality": float(candidates.quality[best]),
            "coverage": float(coverageGain[best]), "gain": float(geometricGain[best]),
            "anomaly": float(anomalyNorm[best]), "redundancy": float(redundancy[best]),
        })
        maxSimilarity = np.maximum(maxSimilarity, candidates.embeddings @ candidates.embeddings[best])
        if usePoses:
            covered |= coverageMatrix[best]
            angles = np.degrees(np.arccos(np.clip(candidates.viewDirections @ candidates.viewDirections[best], -1, 1)))
            minAngle = np.minimum(minAngle, angles)
    for i in np.flatnonzero(available):
        rejectedReasons[int(i)] = "marginal utility below threshold" if targetCount is None else "fixed count reached"
    finalCoverage = float(covered.mean()) if usePoses else float("nan")
    return SelectionResult(selected, utilities, rejectedReasons, finalCoverage)


# Uniform temporal subsampling baseline used in ablations
def uniformSelection(count: int, target: int) -> list[int]:
    if target >= count:
        return list(range(count))
    return sorted(set(np.linspace(0, count - 1, target).round().astype(int).tolist()))
