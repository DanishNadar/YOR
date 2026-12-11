import numpy as np
import pytest

from yor.anomaly.detectors import HeuristicDetector, IsolationForestDetector, MahalanobisDetector, combineScores
from yor.anomaly.features import FrameFeatureTable, conditionOnViewpoint
from yor.anomaly.quality import measureQuality, perceptualHash
from yor.anomaly.regional import analyzeRegions
from yor.anomaly.temporal import GruForecaster, TemporalConfig, rocAuc
from yor.anomaly.weights import RejectionPolicy, frameWeights, regionalWeights
from yor.evaluation.corruptions import defocusBlur, exposureShift, occlusion
from yor.selection.giy import CostRecord, ReconstructionState, computeGiyProxy, viewSphereCoverage
from yor.selection.keyframes import KeyframeCandidates, SelectionConfig, imageEmbedding, selectKeyframes, uniformSelection
from tests.fixtures.synthetic import texturedSequence


def buildTable(images):
    table = FrameFeatureTable.empty([str(i) for i in range(len(images))])
    for i, image in enumerate(images):
        table.values[i, :8] = measureQuality(image).toVector()
    return table


def test_quality_detects_blur_and_exposure():
    image = texturedSequence(1)[0]
    sharp, blurred = measureQuality(image), measureQuality(defocusBlur(image, 5))
    assert blurred.sharpness < 0.2 * sharp.sharpness
    dark = measureQuality(exposureShift(image, -5))
    assert dark.underexposed > 0.5


def test_detectors_rank_corrupted_frames_highest():
    images = texturedSequence(40)
    corrupted = {7: defocusBlur(images[7], 6), 19: exposureShift(images[19], -5), 31: defocusBlur(images[31], 8)}
    for index, image in corrupted.items():
        images[index] = image
    table = buildTable(images)
    labels = np.zeros(40)
    labels[list(corrupted)] = 1
    heuristic = HeuristicDetector().score(table)
    mahalanobis = MahalanobisDetector().score(table)
    forest = IsolationForestDetector().score(table)
    for result in (heuristic, mahalanobis, forest):
        assert rocAuc(result.scores, labels) > 0.95, result.method
    assert heuristic.hardReject[19]
    assert any("blur" in r for r in heuristic.reasons[7])
    combined = combineScores([heuristic, mahalanobis, forest])
    assert set(np.argsort(-combined)[:3]) == set(corrupted)


def test_viewpoint_conditioning_removes_expected_change():
    rng = np.random.default_rng(0)
    delta = rng.uniform(0, 30, 200)
    change = 0.01 * delta + rng.normal(scale=0.01, size=200)
    change[50] += 1.0
    conditioned = conditionOnViewpoint(change[:, None], delta)[:, 0]
    assert np.corrcoef(conditioned[np.arange(200) != 50], delta[np.arange(200) != 50])[0, 1] < 0.1
    assert np.argmax(conditioned) == 50


def test_soft_and_hard_weights():
    scores = np.array([0.0, 1.0, 5.0])
    soft = frameWeights(scores, RejectionPolicy("soft", softLambda=1.0))
    assert soft == pytest.approx(np.exp(-scores))
    hard = frameWeights(scores, RejectionPolicy("hard", hardThreshold=3.0))
    assert hard.tolist() == [1, 1, 0]
    forced = frameWeights(scores, RejectionPolicy("soft"), hardReject=np.array([True, False, False]))
    assert forced[0] == 0


def test_regional_occlusion_is_localized():
    images = texturedSequence(9)
    occluded, mask = occlusion(images[4], 0.06, seed=3)
    images[4] = occluded
    analysis = analyzeRegions(images, rows=4, cols=4)
    weights = regionalWeights(np.ones(9), analysis.visibility, analysis.anomaly)
    worst = np.argsort(weights[4])[:2]
    regionMask = mask.reshape(4, mask.shape[0] // 4, 4, mask.shape[1] // 4).mean(axis=(1, 3)).ravel()
    assert regionMask[worst].max() > 0
    # Regions far from the occluder keep most of their weight
    assert np.median(weights[4]) > 0.5 * np.median(weights[3])


def test_keyframe_selection_prefers_coverage_and_rejects_anomalies():
    count = 120
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    directions = np.stack([np.cos(angles), np.zeros(count), np.sin(angles)], 1)
    rng = np.random.default_rng(0)
    embeddings = np.repeat(rng.normal(size=(12, 32)), 10, axis=0) + rng.normal(scale=0.01, size=(count, 32))
    anomaly = np.zeros(count)
    anomaly[5] = 10
    candidates = KeyframeCandidates([str(i) for i in range(count)], np.ones(count), anomaly, embeddings, np.ones(count), directions)
    fixed = selectKeyframes(candidates, SelectionConfig(mode="fixed", count=12))
    assert len(fixed.selectedIndices) == 12
    assert 5 not in fixed.selectedIndices
    selectedAngles = np.sort(angles[fixed.selectedIndices])
    gaps = np.diff(np.concatenate([selectedAngles, selectedAngles[:1] + 2 * np.pi]))
    assert gaps.max() < np.deg2rad(60)
    adaptive = selectKeyframes(candidates, SelectionConfig(mode="adaptive", minUtility=0.9))
    assert 3 <= len(adaptive.selectedIndices) < count
    assert uniformSelection(10, 3) == [0, 4, 9] or len(uniformSelection(10, 3)) == 3


def test_image_embedding_similarity():
    images = texturedSequence(3)
    a, b = imageEmbedding(images[0]), imageEmbedding(images[0])
    assert float(a @ b) == pytest.approx(1.0)


def test_giy_is_labelled_proxy():
    before = ReconstructionState(coverage=0.2, meanResidualPx=2.0, reliableCorrespondences=100)
    after = ReconstructionState(coverage=0.5, meanResidualPx=1.0, reliableCorrespondences=1000)
    result = computeGiyProxy(before, after, CostRecord(30, 1e9, 1e8, 20))
    assert result.isProxy and "NOT" in result.definition
    assert result.giy > 0 and result.coverageGain == pytest.approx(0.3)
    centers = np.array([[np.cos(a), 0, np.sin(a)] for a in np.linspace(0, 2 * np.pi, 36)])
    assert 0 < viewSphereCoverage(centers, np.zeros(3)) < 1


def test_perceptual_hash_detects_duplicates():
    images = texturedSequence(5)
    assert (perceptualHash(images[0]) != perceptualHash(images[0].copy())).sum() == 0


def test_temporal_forecaster_trains_and_detects(tmp_path):
    rng = np.random.default_rng(0)
    steps = np.arange(300)
    clean = np.stack([np.sin(steps / 10), np.cos(steps / 13), np.sin(steps / 7) * 0.5], 1) + rng.normal(scale=0.02, size=(300, 3))
    model = GruForecaster(3, 1, TemporalConfig(window=5, epochs=40, hiddenSize=32))
    history = model.fit([clean[:200]])
    assert history["trainingLoss"][-1] < history["trainingLoss"][0]
    test = clean[200:].copy()
    labels = np.zeros(len(test))
    for index in (30, 60, 80):
        test[index] += np.array([1.5, -1.5, 1.0])
        labels[index] = 1
    scores = model.anomalyScores(test)
    assert rocAuc(scores[5:], labels[5:]) > 0.95
    path = tmp_path / "forecaster.pt"
    model.save(path)
    reloaded = GruForecaster.load(path)
    assert np.allclose(reloaded.anomalyScores(test), scores, atol=1e-5)
