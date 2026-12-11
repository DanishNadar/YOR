from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class LossWeights:
    reprojection: float = 1.0
    landmark: float = 0.0
    fiducial: float = 0.0
    depth: float = 0.0
    normal: float = 0.0
    smoothness: float = 0.0
    temporal: float = 0.0
    completion: float = 0.0
    prior: float = 0.0


@dataclass
class ObjectiveInputs:
    intrinsics: torch.Tensor
    observations: torch.Tensor
    observationCamera: torch.Tensor
    observationPoint: torch.Tensor
    observationWeight: torch.Tensor
    fiducialObservations: torch.Tensor | None = None
    fiducialCamera: torch.Tensor | None = None
    fiducialCorner: torch.Tensor | None = None
    fiducialWeight: torch.Tensor | None = None
    landmarkTargets: torch.Tensor | None = None
    landmarkPoint: torch.Tensor | None = None
    depthTargets: torch.Tensor | None = None
    depthCamera: torch.Tensor | None = None
    depthPoint: torch.Tensor | None = None
    priorPoints: torch.Tensor | None = None
    previousPoints: torch.Tensor | None = None
    neighbourPairs: torch.Tensor | None = None
    extras: dict = field(default_factory=dict)


def axisAngleToMatrix(axisAngle: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(axisAngle, dim=-1, keepdim=True).clamp_min(1e-12)
    axis = axisAngle / theta
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(axisAngle.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=axisAngle.dtype).expand_as(skew)
    sin = torch.sin(theta)[..., None]
    cos = torch.cos(theta)[..., None]
    return eye + sin * skew + (1 - cos) * skew @ skew


def project(intrinsics: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    cameraPoints = torch.einsum("nij,nj->ni", rotation, points) + translation
    z = cameraPoints[:, 2:3].clamp_min(1e-6)
    normalized = cameraPoints[:, :2] / z
    return torch.stack([intrinsics[0] * normalized[:, 0] + intrinsics[2], intrinsics[1] * normalized[:, 1] + intrinsics[3]], 1)


# Robust Cauchy ρ(s) = c² log(1 + s/c²) applied to squared residual norms
def cauchy(squared: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
    return scale**2 * torch.log1p(squared / scale**2)


# L_total = Σ λ_k L_k for the terms that have inputs; returns total and per-term values for logging
def totalObjective(rotations: torch.Tensor, translations: torch.Tensor, points: torch.Tensor, fiducialPoints: torch.Tensor | None, inputs: ObjectiveInputs, weights: LossWeights) -> tuple[torch.Tensor, dict[str, float]]:
    terms: dict[str, torch.Tensor] = {}
    rotationMatrices = axisAngleToMatrix(rotations)
    cam = inputs.observationCamera
    predicted = project(inputs.intrinsics, rotationMatrices[cam], translations[cam], points[inputs.observationPoint])
    terms["reprojection"] = (inputs.observationWeight * cauchy(((predicted - inputs.observations) ** 2).sum(1))).sum() / inputs.observationWeight.sum().clamp_min(1e-9)
    # L_fid = Σ_i Σ_j w_ij ρ(||f_ij − π(K_i, R_i, t_i, F_j)||²)
    if fiducialPoints is not None and inputs.fiducialObservations is not None and weights.fiducial > 0:
        fc = inputs.fiducialCamera
        fiducialPredicted = project(inputs.intrinsics, rotationMatrices[fc], translations[fc], fiducialPoints[inputs.fiducialCorner])
        terms["fiducial"] = (inputs.fiducialWeight * cauchy(((fiducialPredicted - inputs.fiducialObservations) ** 2).sum(1))).sum() / inputs.fiducialWeight.sum().clamp_min(1e-9)
    if inputs.landmarkTargets is not None and weights.landmark > 0:
        terms["landmark"] = ((points[inputs.landmarkPoint] - inputs.landmarkTargets) ** 2).sum(1).mean()
    if inputs.depthTargets is not None and weights.depth > 0:
        dc = inputs.depthCamera
        cameraPoints = torch.einsum("nij,nj->ni", rotationMatrices[dc], points[inputs.depthPoint]) + translations[dc]
        terms["depth"] = ((cameraPoints[:, 2] - inputs.depthTargets) ** 2).mean()
    if inputs.neighbourPairs is not None and weights.smoothness > 0:
        a, b = inputs.neighbourPairs.unbind(1)
        terms["smoothness"] = ((points[a] - points[b]) ** 2).sum(1).mean()
    if inputs.previousPoints is not None and weights.temporal > 0:
        terms["temporal"] = ((points - inputs.previousPoints) ** 2).sum(1).mean()
    if inputs.priorPoints is not None and weights.prior > 0:
        terms["prior"] = ((points - inputs.priorPoints) ** 2).sum(1).mean()
    total = sum(getattr(weights, name) * value for name, value in terms.items())
    return total, {name: float(value.detach()) for name, value in terms.items()}


def optimizeObjective(rotations: torch.Tensor, translations: torch.Tensor, points: torch.Tensor, fiducialPoints: torch.Tensor | None, inputs: ObjectiveInputs, weights: LossWeights, iterations: int = 300, learningRate: float = 1e-2, fixFirstCamera: bool = True) -> dict:
    parameters = [rotations, translations, points] + ([fiducialPoints] if fiducialPoints is not None else [])
    for p in parameters:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(parameters, lr=learningRate)
    history = []
    for _ in range(iterations):
        optimizer.zero_grad()
        total, terms = totalObjective(rotations, translations, points, fiducialPoints, inputs, weights)
        total.backward()
        if fixFirstCamera:
            rotations.grad[0] = 0
            translations.grad[0] = 0
        optimizer.step()
        history.append({"total": float(total.detach()), **terms})
    return {"history": history, "initial": history[0], "final": history[-1]}
