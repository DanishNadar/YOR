from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EvidencePriorConfig:
    evidenceHalfWeight: float = 3.0
    uncertaintyScale: float = 1.0
    geometryLambda: float = 0.1
    temporalLambda: float = 0.0
    iterations: int = 50


# α(x) ∈ [0,1): grows with accumulated observation weight, shrinks with observation uncertainty
def evidenceWeight(observationWeight: np.ndarray, observationUncertainty: np.ndarray | None, config: EvidencePriorConfig) -> np.ndarray:
    alpha = observationWeight / (observationWeight + config.evidenceHalfWeight)
    if observationUncertainty is not None:
        alpha = alpha / (1.0 + config.uncertaintyScale * np.nan_to_num(observationUncertainty, nan=np.inf))
    return np.clip(np.nan_to_num(alpha, nan=0.0), 0.0, 1.0)


def gridLaplacian(field: np.ndarray) -> np.ndarray:
    padded = np.pad(field, 1, mode="edge")
    neighbours = np.zeros_like(field)
    for axis in range(field.ndim):
        forward = [slice(1, -1)] * field.ndim
        backward = [slice(1, -1)] * field.ndim
        forward[axis] = slice(2, None)
        backward[axis] = slice(None, -2)
        neighbours += padded[tuple(forward)] + padded[tuple(backward)]
    return neighbours - 2 * field.ndim * field


# Minimises Σ α(x)(D−D_obs)² + (1−α(x))(D−D_prior)² + λ_g|∇D|² + λ_t(D−D_prev)² by Jacobi iteration on the grid
def fuseEvidenceWithPrior(observed: np.ndarray, prior: np.ndarray, alpha: np.ndarray, config: EvidencePriorConfig, previous: np.ndarray | None = None) -> np.ndarray:
    observedFilled = np.where(np.isfinite(observed), observed, prior)
    alpha = np.where(np.isfinite(observed), alpha, 0.0)
    dataTerm = alpha * observedFilled + (1 - alpha) * prior
    temporalWeight = config.temporalLambda if previous is not None else 0.0
    previousField = previous if previous is not None else np.zeros_like(prior)
    neighbourCount = 2 * prior.ndim
    result = dataTerm.copy()
    for _ in range(config.iterations):
        neighbourSum = gridLaplacian(result) + neighbourCount * result
        result = (dataTerm + config.geometryLambda * neighbourSum + temporalWeight * previousField) / (1.0 + config.geometryLambda * neighbourCount + temporalWeight)
    return result


def evidencePriorObjective(field: np.ndarray, observed: np.ndarray, prior: np.ndarray, alpha: np.ndarray, config: EvidencePriorConfig) -> float:
    observedFilled = np.where(np.isfinite(observed), observed, field)
    gradients = sum(np.sum(np.diff(field, axis=a) ** 2) for a in range(field.ndim))
    return float(np.sum(alpha * (field - observedFilled) ** 2) + np.sum((1 - alpha) * (field - prior) ** 2) + config.geometryLambda * gradients)
