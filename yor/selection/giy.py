from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

proxyDefinition = (
    "Heuristic proxy for H(G) − H(G|I_S): weighted sum of coverage improvement, mean reprojection-residual reduction, "
    "pose-uncertainty reduction, depth-consistency improvement and new reliable correspondences. "
    "It is NOT a measured information-theoretic entropy."
)


@dataclass
class ReconstructionState:
    coverage: float = 0.0
    meanResidualPx: float = float("nan")
    poseUncertainty: float = float("nan")
    depthConsistency: float = float("nan")
    reliableCorrespondences: int = 0


@dataclass
class CostRecord:
    runtimeSeconds: float
    peakMemoryBytes: float
    storageBytes: float
    evaluatedObservations: int


@dataclass
class GiyComponents:
    coverageGain: float
    residualReduction: float
    poseUncertaintyReduction: float
    depthConsistencyGain: float
    correspondenceGain: float
    informationProxy: float
    cost: float
    giy: float
    isProxy: bool = True
    definition: str = proxyDefinition

    def asDict(self) -> dict:
        return asdict(self)


def relativeReduction(before: float, after: float) -> float:
    if not (np.isfinite(before) and np.isfinite(after)) or before <= 0:
        return 0.0
    return float((before - after) / before)


# C(S): runtime, memory, storage and evaluated observations normalized by reference budgets
def normalizedCost(cost: CostRecord, runtimeRef: float = 60.0, memoryRef: float = 4 * 1024**3, storageRef: float = 1024**3, observationRef: float = 100.0) -> float:
    return float(cost.runtimeSeconds / runtimeRef + cost.peakMemoryBytes / memoryRef + cost.storageBytes / storageRef + cost.evaluatedObservations / observationRef) + 1e-6


def computeGiyProxy(before: ReconstructionState, after: ReconstructionState, cost: CostRecord, weights: dict[str, float] | None = None) -> GiyComponents:
    w = {"coverage": 1.0, "residual": 0.5, "pose": 0.5, "depth": 0.5, "correspondences": 0.5, **(weights or {})}
    coverageGain = after.coverage - before.coverage
    residualReduction = relativeReduction(before.meanResidualPx, after.meanResidualPx)
    poseReduction = relativeReduction(before.poseUncertainty, after.poseUncertainty)
    depthGain = (after.depthConsistency - before.depthConsistency) if np.isfinite(before.depthConsistency) and np.isfinite(after.depthConsistency) else 0.0
    correspondenceGain = float(np.log1p(max(0, after.reliableCorrespondences - before.reliableCorrespondences)) / np.log1p(1e5))
    information = (w["coverage"] * coverageGain + w["residual"] * residualReduction + w["pose"] * poseReduction
                   + w["depth"] * depthGain + w["correspondences"] * correspondenceGain)
    totalCost = normalizedCost(cost)
    return GiyComponents(coverageGain, residualReduction, poseReduction, depthGain, correspondenceGain, information, totalCost, information / totalCost)


# Coverage of viewing directions around an object centre, in [0, 1]
def viewSphereCoverage(cameraCenters: np.ndarray, objectCenter: np.ndarray, bins: int = 256, angleDeg: float = 12.0) -> float:
    from yor.selection.keyframes import fibonacciSphere

    if len(cameraCenters) == 0:
        return 0.0
    directions = cameraCenters - objectCenter
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
    sphere = fibonacciSphere(bins)
    return float(((directions @ sphere.T) > np.cos(np.deg2rad(angleDeg))).any(axis=0).mean())


# Pose uncertainty proxy: mean 1/sqrt(observations) over registered images
def poseUncertaintyProxy(observationsPerImage: np.ndarray) -> float:
    if len(observationsPerImage) == 0:
        return float("nan")
    return float(np.mean(1.0 / np.sqrt(np.maximum(observationsPerImage, 1))))
