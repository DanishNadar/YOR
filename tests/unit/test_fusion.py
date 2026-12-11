import numpy as np
import pytest
import torch

from yor.core.cameras import CameraPose, Intrinsics, projectPoints
from yor.core.representation import GeometryBundle, Provenance
from yor.fusion.adaptive import EvidencePriorConfig, evidencePriorObjective, evidenceWeight, fuseEvidenceWithPrior
from yor.fusion.completion import fillMissingPoses, measuredOnlyMesh, poissonReconstruct
from yor.fusion.objective import LossWeights, ObjectiveInputs, optimizeObjective
from yor.fusion.tsdf import TsdfConfig, TsdfVolume
from yor.fusion.weighted import covarianceIntersection, correlationAwareFusion, informationFusion, weightedFusion


def test_weighted_fusion_formula():
    values = np.array([[1.0, 10.0], [3.0, 20.0]])
    weights = np.array([[1.0, 0.0], [3.0, 2.0]])
    fused, total = weightedFusion(values, weights)
    assert fused[0] == pytest.approx((1 * 1 + 3 * 3) / 4)
    assert fused[1] == pytest.approx(20.0)
    assert np.allclose(total, [4, 2])


def test_information_fusion_reduces_variance():
    means = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    covariances = np.stack([np.eye(3), np.eye(3)])
    mean, covariance = informationFusion(means, covariances)
    assert np.allclose(mean, [0.5, 0, 0])
    assert np.allclose(covariance, 0.5 * np.eye(3))


def test_covariance_intersection_is_conservative():
    means = np.array([[0.0, 0, 0], [0.0, 0, 0]])
    covariances = np.stack([np.diag([1.0, 4, 4]), np.diag([4.0, 1, 4])])
    _, ciCovariance, omega = covarianceIntersection(means, covariances)
    _, independent = informationFusion(means, covariances)
    assert omega.sum() == pytest.approx(1.0)
    assert np.trace(ciCovariance) >= np.trace(independent) - 1e-9


def test_correlated_fusion_inflates_variance():
    means = np.zeros((10, 3))
    covariances = np.stack([np.eye(3)] * 10)
    _, independent = informationFusion(means, covariances)
    _, correlated = correlationAwareFusion(means, covariances, 0.5)
    assert np.trace(correlated) > np.trace(independent)


def sphereDepth(intrinsics, pose, radius):
    v, u = np.mgrid[0:intrinsics.height, 0:intrinsics.width]
    rays = np.stack([(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, np.ones_like(u, float)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    centerCamera = pose.translation
    b = rays @ centerCamera
    disc = b**2 - (centerCamera @ centerCamera - radius**2)
    distance = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0)), np.nan)
    return distance * rays[..., 2]


def test_tsdf_reconstructs_sphere_and_respects_channels():
    intrinsics = Intrinsics.fromFov(96, 96, 50)
    config = TsdfConfig.fromBounds(np.full(3, -0.6), np.full(3, 0.6), 0.03)
    volume = TsdfVolume(config)
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        eye = 2.0 * np.array([np.cos(angle), 0.3, np.sin(angle)])
        pose = CameraPose.lookAt(eye, np.zeros(3))
        volume.integrate(sphereDepth(intrinsics, pose, 0.4), intrinsics, pose, channel="measured")
    mesh = volume.extractMesh()
    radii = np.linalg.norm(mesh.positions, axis=1)
    assert abs(np.median(radii) - 0.4) < 0.02
    outward = np.sum(mesh.get("normals") * mesh.positions, axis=1)
    assert (outward > 0).mean() > 0.95
    assert set(np.unique(mesh.get("provenance"))) == {int(Provenance.MULTIVIEW_ESTIMATED)}
    with pytest.raises(ValueError):
        volume.extractMesh(channels=("generative",))


def test_evidence_prior_transitions():
    config = EvidencePriorConfig(evidenceHalfWeight=2.0, geometryLambda=0.0)
    weights = np.array([0.0, 2.0, 1000.0])
    alpha = evidenceWeight(weights, None, config)
    assert alpha[0] == 0 and alpha[1] == pytest.approx(0.5) and alpha[2] > 0.99
    observed = np.array([1.0, 1.0, 1.0])
    prior = np.zeros(3)
    fused = fuseEvidenceWithPrior(observed, prior, alpha, config)
    assert np.allclose(fused, alpha)


def test_evidence_prior_smoothing_decreases_objective():
    rng = np.random.default_rng(0)
    config = EvidencePriorConfig(geometryLambda=0.5, iterations=200)
    prior = np.zeros((16, 16))
    observed = rng.normal(size=(16, 16))
    observed[:, :8] = np.nan
    alpha = evidenceWeight(np.full((16, 16), 5.0), None, config)
    naive = np.where(np.isfinite(observed), alpha * observed, prior)
    fused = fuseEvidenceWithPrior(observed, prior, alpha, config)
    assert evidencePriorObjective(fused, observed, prior, alpha, config) < evidencePriorObjective(naive, observed, prior, alpha, config)


def test_poisson_labels_unsupported_vertices():
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(4000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    capped = directions[directions[:, 2] < 0.5]
    points = GeometryBundle(capped * 0.5)
    points.setAttribute("normals", capped)
    points.fillProvenance(Provenance.TRIANGULATED)
    mesh = poissonReconstruct(points, depth=6, densityQuantile=0.0)
    provenance = mesh.get("provenance")
    assert (provenance == Provenance.REPAIR_GENERATED).any()
    assert (provenance == Provenance.TRIANGULATED).any()
    measured = measuredOnlyMesh(mesh)
    assert measured.count < mesh.count
    assert (measured.positions[:, 2] < 0.5 * 0.55).all()


def test_fill_missing_poses_interpolates():
    poses = [CameraPose.lookAt(np.array([0.0, 0, -2]), np.zeros(3)), None, CameraPose.lookAt(np.array([2.0, 0, 0]), np.zeros(3))]
    filled, flags = fillMissingPoses(poses, np.array([0.0, 1.0, 2.0]))
    assert flags.tolist() == [False, True, False]
    assert np.allclose(filled[1].center, [1, 0, -1])


def test_objective_bundle_adjustment_reduces_reprojection():
    rng = np.random.default_rng(0)
    intrinsics = Intrinsics.fromFov(320, 240, 60)
    truePoints = rng.uniform(-0.5, 0.5, size=(60, 3))
    poses = [CameraPose.lookAt(np.array([2 * np.sin(a), 0.2, -2 * np.cos(a)]), np.zeros(3)) for a in np.linspace(-0.4, 0.4, 4)]
    observations, cams, ids = [], [], []
    for c, pose in enumerate(poses):
        pixels, _ = projectPoints(intrinsics, pose, truePoints)
        observations.append(pixels)
        cams += [c] * len(truePoints)
        ids += list(range(len(truePoints)))
    import cv2

    rotations = torch.tensor(np.array([cv2.Rodrigues(p.rotation)[0].ravel() for p in poses]), dtype=torch.float64)
    translations = torch.tensor(np.array([p.translation for p in poses]), dtype=torch.float64)
    noisy = torch.tensor(truePoints + rng.normal(scale=0.03, size=truePoints.shape), dtype=torch.float64)
    inputs = ObjectiveInputs(
        torch.tensor([intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy], dtype=torch.float64),
        torch.tensor(np.concatenate(observations)), torch.tensor(cams), torch.tensor(ids), torch.ones(len(cams), dtype=torch.float64),
    )
    result = optimizeObjective(rotations, translations, noisy, None, inputs, LossWeights(), iterations=200, learningRate=5e-3)
    assert result["final"]["reprojection"] < 0.1 * result["initial"]["reprojection"]
