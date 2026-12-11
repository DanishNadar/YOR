from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from yor.core.cameras import CameraPose, angularDistanceDeg, umeyamaAlignment


def samplePoints(vertices: np.ndarray, faces: np.ndarray | None, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    if faces is None or len(faces) == 0:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(vertices), min(count, len(vertices)), replace=False)
        return vertices[chosen], None
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    points, faceIndex = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return np.asarray(points), np.asarray(mesh.face_normals[faceIndex])


def chamferDistance(pointsA: np.ndarray, pointsB: np.ndarray) -> dict[str, float]:
    distanceAB = cKDTree(pointsB).query(pointsA)[0]
    distanceBA = cKDTree(pointsA).query(pointsB)[0]
    return {
        "chamferL1": float(0.5 * (distanceAB.mean() + distanceBA.mean())),
        "chamferL2": float(0.5 * ((distanceAB**2).mean() + (distanceBA**2).mean())),
        "accuracyMean": float(distanceAB.mean()),
        "completenessMean": float(distanceBA.mean()),
        "hausdorff": float(max(distanceAB.max(), distanceBA.max())),
        "hausdorff95": float(max(np.percentile(distanceAB, 95), np.percentile(distanceBA, 95))),
    }


def fScore(predicted: np.ndarray, reference: np.ndarray, threshold: float) -> dict[str, float]:
    precision = float((cKDTree(reference).query(predicted)[0] < threshold).mean())
    recall = float((cKDTree(predicted).query(reference)[0] < threshold).mean())
    score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "fScore": score, "threshold": threshold}


def normalConsistency(pointsA: np.ndarray, normalsA: np.ndarray, pointsB: np.ndarray, normalsB: np.ndarray) -> float:
    _, indexAB = cKDTree(pointsB).query(pointsA)
    _, indexBA = cKDTree(pointsA).query(pointsB)
    forward = np.abs(np.sum(normalsA * normalsB[indexAB], axis=1))
    backward = np.abs(np.sum(normalsB * normalsA[indexBA], axis=1))
    return float(0.5 * (forward.mean() + backward.mean()))


def pointToSurfaceDistance(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    _, distance, _ = trimesh.proximity.closest_point(mesh, points)
    return np.asarray(distance)


# Surface completeness: fraction of reference surface within threshold of the prediction
def surfaceCompleteness(predicted: np.ndarray, reference: np.ndarray, threshold: float) -> float:
    return float((cKDTree(predicted).query(reference)[0] < threshold).mean())


def compareGeometry(predictedVertices: np.ndarray, predictedFaces: np.ndarray | None, referenceVertices: np.ndarray, referenceFaces: np.ndarray | None, thresholds: list[float], samples: int = 100000, seed: int = 0) -> dict:
    predictedPoints, predictedNormals = samplePoints(predictedVertices, predictedFaces, samples, seed)
    referencePoints, referenceNormals = samplePoints(referenceVertices, referenceFaces, samples, seed + 1)
    result: dict = chamferDistance(predictedPoints, referencePoints)
    result["fScores"] = [fScore(predictedPoints, referencePoints, t) for t in thresholds]
    if predictedNormals is not None and referenceNormals is not None:
        result["normalConsistency"] = normalConsistency(predictedPoints, predictedNormals, referencePoints, referenceNormals)
    return result


def landmarkError(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    errors = np.linalg.norm(predicted - reference, axis=1)
    return {"mean": float(errors.mean()), "median": float(np.median(errors)), "max": float(errors.max())}


def dimensionalError(measured: float, reference: float) -> dict[str, float]:
    return {"absolute": float(abs(measured - reference)), "relative": float(abs(measured - reference) / reference)}


# Absolute trajectory error after similarity alignment, plus relative rotation error
def poseError(estimated: list[CameraPose], reference: list[CameraPose], withScale: bool = True) -> dict[str, float]:
    estimatedCenters = np.array([p.center for p in estimated])
    referenceCenters = np.array([p.center for p in reference])
    scale, rotation, translation = umeyamaAlignment(estimatedCenters, referenceCenters, withScale)
    aligned = scale * estimatedCenters @ rotation.T + translation
    translationErrors = np.linalg.norm(aligned - referenceCenters, axis=1)
    rotationErrors = [angularDistanceDeg(e.rotation @ rotation.T, r.rotation) for e, r in zip(estimated, reference)]
    return {"ateRmse": float(np.sqrt(np.mean(translationErrors**2))), "rotationErrorMeanDeg": float(np.mean(rotationErrors)), "alignmentScale": float(scale)}


# Standard monocular depth metrics after optional median scaling
def depthError(predicted: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None, medianScale: bool = True) -> dict[str, float]:
    valid = np.isfinite(predicted) & np.isfinite(reference) & (reference > 0) & (predicted > 0)
    if mask is not None:
        valid &= mask
    p, r = predicted[valid], reference[valid]
    if medianScale:
        p = p * np.median(r) / np.median(p)
    ratio = np.maximum(p / r, r / p)
    return {
        "absRel": float(np.mean(np.abs(p - r) / r)),
        "rmse": float(np.sqrt(np.mean((p - r) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "medianScaled": medianScale,
    }


# Temporal consistency for geometry sequences with fixed topology: mean per-vertex acceleration magnitude
def temporalConsistency(sequence: np.ndarray) -> float:
    if len(sequence) < 3:
        return float("nan")
    acceleration = sequence[2:] - 2 * sequence[1:-1] + sequence[:-2]
    return float(np.linalg.norm(acceleration, axis=-1).mean())
