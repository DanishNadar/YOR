from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RejectionPolicy:
    mode: str = "soft"
    softLambda: float = 1.0
    hardThreshold: float = 3.0
    minWeight: float = 1e-3


# w_t = exp(−λ A_t); hard-rejected frames get 0 regardless of mode
def frameWeights(anomalyScores: np.ndarray, policy: RejectionPolicy, hardReject: np.ndarray | None = None) -> np.ndarray:
    scores = np.asarray(anomalyScores, dtype=np.float64)
    if policy.mode == "soft":
        weights = np.exp(-policy.softLambda * scores)
        weights[weights < policy.minWeight] = 0.0
    elif policy.mode == "hard":
        weights = (scores < policy.hardThreshold).astype(np.float64)
    elif policy.mode == "none":
        weights = np.ones_like(scores)
    else:
        raise ValueError(f"unknown rejection mode {policy.mode}")
    if hardReject is not None:
        weights = np.where(hardReject, 0.0, weights)
    return weights


# w_tj = q_t · v_tj · exp(−λ A_tj)
def regionalWeights(frameQuality: np.ndarray, visibility: np.ndarray, regionalAnomaly: np.ndarray, softLambda: float = 1.0) -> np.ndarray:
    return np.clip(frameQuality, 0, 1)[:, None] * np.clip(visibility, 0, 1) * np.exp(-softLambda * regionalAnomaly)


# Bilinear lookup of a region-weight grid at pixel coordinates, used when fusing correspondences or depth
def sampleRegionWeight(regionWeights: np.ndarray, rows: int, cols: int, pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    grid = regionWeights.reshape(rows, cols)
    gx = np.clip(pixels[:, 0] / width * cols - 0.5, 0, cols - 1)
    gy = np.clip(pixels[:, 1] / height * rows - 0.5, 0, rows - 1)
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = gx - x0, gy - y0
    return (grid[y0, x0] * (1 - fx) * (1 - fy) + grid[y0, x1] * fx * (1 - fy) + grid[y1, x0] * (1 - fx) * fy + grid[y1, x1] * fx * fy)


# Quality term q_t in [0,1] from sharpness rank and exposure; used inside regional weights
def frameQualityScore(logSharpness: np.ndarray, underexposed: np.ndarray, overexposed: np.ndarray) -> np.ndarray:
    ranks = np.argsort(np.argsort(logSharpness)) / max(1, len(logSharpness) - 1)
    exposurePenalty = np.clip(1.0 - 1.5 * np.maximum(underexposed, overexposed), 0, 1)
    return (0.3 + 0.7 * ranks) * exposurePenalty
