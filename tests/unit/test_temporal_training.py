import cv2
import numpy as np

from tests.fixtures.synthetic import texturedSequence
from yor.anomaly.temporal import TemporalConfig
from yor.anomaly.training import corruptSequence, trainTemporalModel


def writeFrames(directory, frames):
    directory.mkdir()
    for index, frame in enumerate(frames):
        cv2.imwrite(str(directory / f"frame_{index:04d}.png"), frame)


# Training writes a checkpoint and an evaluation whose labels come from genuinely corrupted images
def test_train_temporal_model_reports_auc(tmp_path):
    writeFrames(tmp_path / "trainA", texturedSequence(40, seed=1))
    writeFrames(tmp_path / "trainB", texturedSequence(40, seed=2))
    writeFrames(tmp_path / "eval", texturedSequence(40, seed=3))
    result = trainTemporalModel([tmp_path / "trainA", tmp_path / "trainB"], tmp_path / "eval", tmp_path / "gru.pt", 0.2, TemporalConfig(window=4, epochs=20, hiddenSize=16))
    assert (tmp_path / "gru.pt").exists() and (tmp_path / "gru.eval.json").exists()
    assert 0.0 <= result["rocAucGru"] <= 1.0
    assert len(result["injected"]) == 8


def test_corrupt_sequence_changes_only_labelled_frames():
    frames = texturedSequence(20, seed=4)
    corrupted, labels, _ = corruptSequence(frames, 0.25, seed=0)
    for frame, changed, label in zip(frames, corrupted, labels):
        if not label:
            assert np.array_equal(frame, changed)
    assert labels.sum() == 5
