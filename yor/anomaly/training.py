from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from yor.anomaly.quality import measureQuality
from yor.anomaly.temporal import GruForecaster, TemporalConfig, rocAuc
from yor.evaluation.corruptions import corruptionRegistry

imageSuffixes = {".jpg", ".jpeg", ".png"}


# Per-frame quality vector (8 image statistics) plus photometric change to the previous frame
def qualitySequence(images: list[np.ndarray]) -> np.ndarray:
    rows, previous = [], None
    for image in images:
        thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (96, 72)).astype(np.float32)
        change = 0.0 if previous is None else float(np.mean(np.abs(thumb - previous)) / 255)
        rows.append(np.append(measureQuality(image).toVector(), change))
        previous = thumb
    return np.array(rows, dtype=np.float32)


def loadFrames(frameDir: Path, maxLongSide: int = 640) -> list[np.ndarray]:
    frames = []
    for path in sorted(p for p in Path(frameDir).iterdir() if p.suffix.lower() in imageSuffixes):
        image = cv2.imread(str(path))
        scale = maxLongSide / max(image.shape[:2])
        frames.append(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image)
    return frames


# Injects real image corruptions into a held-out clean sequence; returns corrupted frames and 0/1 labels
def corruptSequence(frames: list[np.ndarray], fraction: float, seed: int) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    labels = np.zeros(len(frames), np.int64)
    kinds = sorted(corruptionRegistry)
    applied = []
    corrupted = [f.copy() for f in frames]
    for index in rng.choice(len(frames), max(1, int(round(fraction * len(frames)))), replace=False):
        kind = kinds[len(applied) % len(kinds)]
        corrupted[index] = corruptionRegistry[kind](frames[index], float(rng.uniform(0.4, 1.0)), int(seed + index))
        labels[index] = 1
        applied.append(f"{index}:{kind}")
    return corrupted, labels, applied


# Trains the GRU forecaster on clean sequences, then measures ROC-AUC on a held-out sequence with injected corruptions
def trainTemporalModel(trainDirs: list[Path], evalDir: Path, output: Path, corruptFraction: float = 0.1, config: TemporalConfig | None = None, seed: int = 0) -> dict:
    from yor.anomaly.detectors import MahalanobisDetector

    started = time.perf_counter()
    config = config or TemporalConfig(seed=seed)
    trainSequences = [qualitySequence(loadFrames(d)) for d in trainDirs]
    model = GruForecaster(trainSequences[0].shape[1], 1, config)
    history = model.fit(trainSequences)
    model.save(output)
    clean = loadFrames(evalDir)
    corrupted, labels, applied = corruptSequence(clean, corruptFraction, seed)
    evalFeatures = qualitySequence(corrupted)
    gruScores = model.anomalyScores(evalFeatures)
    scored = np.arange(len(labels)) >= config.window
    baseline = MahalanobisDetector(robust=True, viewpointConditioned=False, seed=seed)
    baseline.fit(np.vstack(trainSequences))
    baselineScores = baseline.distances(evalFeatures)
    result = {
        "checkpoint": str(output),
        "trainSequences": [str(d) for d in trainDirs],
        "trainFrames": int(sum(len(s) for s in trainSequences)),
        "evalSequence": str(evalDir),
        "evalFrames": len(labels),
        "injected": applied,
        "rocAucGru": rocAuc(gruScores[scored], labels[scored]),
        "rocAucMahalanobis": rocAuc(baselineScores[scored], labels[scored]),
        "note": "evaluation frames before the GRU window are excluded for both detectors",
        "trainingHistory": history,
        "config": config.__dict__,
        "runtimeSeconds": time.perf_counter() - started,
    }
    Path(output).with_suffix(".eval.json").write_text(json.dumps(result, indent=2, default=float))
    return result
