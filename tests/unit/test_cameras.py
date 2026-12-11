import numpy as np
import pytest

from yor.core.cameras import (
    CameraPose, Intrinsics, angularDistanceDeg, backprojectDepth, interpolatePose, projectPoints, quaternionToRotation,
    robustSimilarity, rotationToQuaternion, slerp, umeyamaAlignment,
)


def randomRotation(rng):
    q = rng.normal(size=4)
    return quaternionToRotation(q / np.linalg.norm(q))


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        rotation = randomRotation(rng)
        assert np.allclose(quaternionToRotation(rotationToQuaternion(rotation)), rotation, atol=1e-9)


def test_slerp_endpoints_and_midpoint_angle():
    rng = np.random.default_rng(2)
    rotationA, rotationB = randomRotation(rng), randomRotation(rng)
    qa, qb = rotationToQuaternion(rotationA), rotationToQuaternion(rotationB)
    assert np.allclose(quaternionToRotation(slerp(qa, qb, 0.0)), rotationA, atol=1e-9)
    assert np.allclose(quaternionToRotation(slerp(qa, qb, 1.0)), rotationB, atol=1e-9)
    middle = quaternionToRotation(slerp(qa, qb, 0.5))
    total = angularDistanceDeg(rotationA, rotationB)
    assert angularDistanceDeg(rotationA, middle) == pytest.approx(total / 2, abs=1e-6)


def test_project_backproject_roundtrip():
    intrinsics = Intrinsics.fromFov(64, 48, 60)
    pose = CameraPose.lookAt(np.array([0.3, -0.2, -3.0]), np.zeros(3))
    depth = np.full((48, 64), 3.0)
    points, valid = backprojectDepth(intrinsics, depth, pose)
    pixels, z = projectPoints(intrinsics, pose, points)
    v, u = np.mgrid[0:48, 0:64]
    assert np.allclose(pixels[:, 0], u[valid], atol=1e-6)
    assert np.allclose(z, 3.0)


def test_lookat_points_camera_at_target():
    pose = CameraPose.lookAt(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]))
    cameraTarget = pose.rotation @ np.zeros(3) + pose.translation
    assert cameraTarget[0] == pytest.approx(0, abs=1e-9) and cameraTarget[1] == pytest.approx(0, abs=1e-9)
    assert cameraTarget[2] > 0
    assert np.allclose(pose.center, [1, 2, 3])


def test_interpolate_pose_midpoint_center():
    poseA = CameraPose.lookAt(np.array([0.0, 0, -2]), np.zeros(3))
    poseB = CameraPose.lookAt(np.array([2.0, 0, 0]), np.zeros(3))
    middle = interpolatePose(poseA, poseB, 0.5)
    assert np.allclose(middle.center, [1, 0, -1])


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(3)
    source = rng.normal(size=(100, 3))
    rotation = randomRotation(rng)
    target = 2.5 * source @ rotation.T + np.array([1, -2, 3])
    scale, estimatedRotation, translation = umeyamaAlignment(source, target)
    assert scale == pytest.approx(2.5)
    assert np.allclose(estimatedRotation, rotation)
    assert np.allclose(translation, [1, -2, 3])


def test_robust_similarity_rejects_outliers():
    rng = np.random.default_rng(4)
    source = rng.normal(size=(200, 3))
    rotation = randomRotation(rng)
    target = 0.5 * source @ rotation.T
    target[:40] += rng.normal(scale=5, size=(40, 3))
    scale, _, _, inliers = robustSimilarity(source, target, threshold=0.05)
    assert scale == pytest.approx(0.5, rel=1e-6)
    assert inliers[40:].all() and inliers[:40].sum() < 3
