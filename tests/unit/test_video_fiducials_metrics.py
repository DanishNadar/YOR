import json

import cv2
import numpy as np
import pytest

from yor.core.cameras import CameraPose, Intrinsics
from yor.evaluation.metrics import chamferDistance, depthError, fScore, poseError, temporalConsistency
from yor.fiducials.detection import detectAprilTags, markerPose
from yor.fiducials.markers import renderBoard, renderMarker
from yor.fiducials.scale import scaleFromKnownReference, scaleFromMarkers
from yor.reconstruction.video import SamplingConfig, extractFrames, probeVideo
from tests.fixtures.synthetic import texturedSequence, writeVideo


@pytest.fixture(scope="module")
def sixtyFpsVideo(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    writeVideo(path, texturedSequence(120, 160, 120), fps=60)
    return path


def test_probe_reads_timestamps(sixtyFpsVideo):
    info = probeVideo(sixtyFpsVideo)
    assert info.frameCount == 120
    assert info.durationMs == pytest.approx(2000, abs=20)
    assert np.allclose(np.diff(info.timestampsMs), 1000 / 60, atol=0.5)


def test_interval_sampling_counts(sixtyFpsVideo, tmp_path):
    for intervalMs, expected in [(50.0, 40), (100.0, 20), (200.0, 10), (33.333, 60)]:
        result = extractFrames(sixtyFpsVideo, tmp_path / str(intervalMs), SamplingConfig(intervalMs=intervalMs))
        assert abs(len(result.frames) - expected) <= 1, intervalMs
        stamps = [f.timestampMs for f in result.frames]
        assert np.all(np.diff(stamps) > 0)
    manifest = json.loads((tmp_path / "50.0" / "extraction.json").read_text())
    assert manifest["timestampSource"] == "container_pts"


def test_interval_below_frame_period_never_duplicates(sixtyFpsVideo, tmp_path):
    result = extractFrames(sixtyFpsVideo, tmp_path / "fine", SamplingConfig(intervalMs=5.0))
    sources = [f.sourceFrameIndex for f in result.frames]
    assert len(sources) == len(set(sources)) == 120
    assert result.requestedSamples > 120
    assert any("no frames are duplicated" in n for n in result.notes)


def test_adaptive_sampling(sixtyFpsVideo, tmp_path):
    result = extractFrames(sixtyFpsVideo, tmp_path / "adaptive", SamplingConfig(strategy="adaptive", adaptiveChangeThreshold=0.05, adaptiveMaxGapMs=400))
    assert 4 <= len(result.frames) < 120


def test_marker_detection_and_pose():
    intrinsics = Intrinsics.fromFov(800, 600, 60)
    canvas = np.full((600, 800), 255, np.uint8)
    marker = cv2.resize(renderMarker(7), (200, 200), interpolation=cv2.INTER_NEAREST)
    canvas[200:400, 300:500] = marker
    detections = detectAprilTags(canvas)
    assert [d.markerId for d in detections] == [7]
    corners = detections[0].corners
    assert np.allclose(corners[0], [299.5, 199.5], atol=1.5)
    assert np.allclose(corners[2], [499.5, 399.5], atol=1.5)
    pose, residual = markerPose(detections[0], 50.0, intrinsics)
    assert residual < 1.5
    expectedDepth = intrinsics.fx * 50.0 / 200.0
    assert pose.translation[2] == pytest.approx(expectedDepth, rel=0.02)


def test_board_rendering_has_detectable_markers():
    image, board = renderBoard([0, 1, 2], sizeMm=30, dpi=150)
    found = sorted(d.markerId for d in detectAprilTags(image))
    assert found == [0, 1, 2]
    assert board.cornerPositionsMm()[1].shape == (4, 3)


def test_metric_scale_from_triangulated_markers():
    intrinsics = Intrinsics.fromFov(640, 480, 60)
    trueScale = 40.0
    cornersMm = np.array([[-15, -15, 0], [15, -15, 0], [15, 15, 0], [-15, 15, 0]], float)
    cornersRecon = cornersMm / trueScale
    poses = {i: CameraPose.lookAt(np.array([0.4 * np.sin(a), -0.2, -1.5 * np.cos(a) - 0.5]), np.zeros(3)) for i, a in enumerate([-0.5, 0.0, 0.5])}
    from yor.core.cameras import projectPoints

    observations = {3: [(i, projectPoints(intrinsics, p, cornersRecon)[0] + np.random.default_rng(i).normal(scale=0.1, size=(4, 2))) for i, p in poses.items()]}
    estimate = scaleFromMarkers(observations, {3: 30.0}, {i: intrinsics for i in poses}, poses)
    assert estimate.scale == pytest.approx(trueScale, rel=0.01)
    assert estimate.residualsPx[3] < 0.5
    reference = scaleFromKnownReference(np.zeros(3), np.array([0.5, 0, 0]), 100.0, 0.001)
    assert reference.scale == pytest.approx(200.0)


def test_geometry_metrics():
    rng = np.random.default_rng(0)
    points = rng.uniform(size=(2000, 3))
    shifted = points + np.array([0.01, 0, 0])
    metrics = chamferDistance(points, shifted)
    assert metrics["chamferL1"] <= 0.0101
    assert fScore(points, shifted, 0.02)["fScore"] == pytest.approx(1.0)
    depth = rng.uniform(1, 5, size=(20, 20))
    assert depthError(depth * 3, depth)["absRel"] == pytest.approx(0, abs=1e-9)
    poses = [CameraPose.lookAt(np.array([np.cos(a), 0.1, np.sin(a)]), np.zeros(3)) for a in np.linspace(0, 1, 5)]
    scaled = [CameraPose(p.rotation, p.translation * 2) for p in poses]
    assert poseError(scaled, poses)["ateRmse"] < 1e-9
    assert temporalConsistency(np.zeros((5, 10, 3))) == 0
