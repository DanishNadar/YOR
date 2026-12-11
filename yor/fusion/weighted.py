from __future__ import annotations

import numpy as np


# P̂_j = Σ_i w_ij P_ij / Σ_i w_ij over observations i of element j; values shape (I, J, ...), weights (I, J)
def weightedFusion(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.clip(np.asarray(weights, dtype=np.float64), 0, None)
    total = weights.sum(axis=0)
    expanded = weights.reshape(weights.shape + (1,) * (values.ndim - weights.ndim))
    fused = (expanded * values).sum(axis=0) / np.maximum(total, 1e-12).reshape(total.shape + (1,) * (values.ndim - weights.ndim))
    return fused, total


# Composite observation weight from confidence, quality, visibility, viewing angle and anomaly reliability
def observationWeight(confidence: np.ndarray, quality: np.ndarray, visibility: np.ndarray, viewCosine: np.ndarray, anomalyReliability: np.ndarray) -> np.ndarray:
    return np.clip(confidence, 0, 1) * np.clip(quality, 0, 1) * np.clip(visibility, 0, 1) * np.clip(viewCosine, 0, 1) * np.clip(anomalyReliability, 0, 1)


# Information-form fusion assuming independent Gaussian observations
def informationFusion(means: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    information = np.linalg.inv(covariances)
    fusedCovariance = np.linalg.inv(information.sum(axis=0))
    fusedMean = fusedCovariance @ np.einsum("nij,nj->i", information, means)
    return fusedMean, fusedCovariance


# Covariance intersection: consistent fusion when cross-correlations are unknown (e.g. overlapping video frames)
def covarianceIntersection(means: np.ndarray, covariances: np.ndarray, iterations: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(means)
    information = np.linalg.inv(covariances)
    omega = np.full(count, 1.0 / count)
    # Projected gradient on the simplex minimising trace of the fused covariance
    for _ in range(iterations):
        fusedInformation = np.einsum("n,nij->ij", omega, information)
        fusedCovariance = np.linalg.inv(fusedInformation)
        gradient = -np.einsum("ij,njk,ki->n", fusedCovariance, information, fusedCovariance)
        step = omega * np.exp(-0.5 * gradient / (np.abs(gradient).max() + 1e-12))
        omega = step / step.sum()
    fusedInformation = np.einsum("n,nij->ij", omega, information)
    fusedCovariance = np.linalg.inv(fusedInformation)
    fusedMean = fusedCovariance @ np.einsum("n,nij,nj->i", omega, information, means)
    return fusedMean, fusedCovariance, omega


# Known pairwise correlation ρ between equally-informative observations reduces the effective sample size
def correlatedEffectiveCount(count: int, correlation: float) -> float:
    return count / (1 + (count - 1) * np.clip(correlation, 0, 1))


def correlationAwareFusion(means: np.ndarray, covariances: np.ndarray, correlation: float) -> tuple[np.ndarray, np.ndarray]:
    fusedMean, fusedCovariance = informationFusion(means, covariances)
    inflation = len(means) / correlatedEffectiveCount(len(means), correlation)
    return fusedMean, fusedCovariance * inflation
