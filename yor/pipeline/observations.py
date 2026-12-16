from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from yor.anomaly.detectors import HeuristicDetector, IsolationForestDetector, MahalanobisDetector, combineScores
from yor.anomaly.features import FrameFeatureTable
from yor.anomaly.quality import measureQuality, perceptualHash
from yor.anomaly.regional import analyzeRegions
from yor.anomaly.weights import RejectionPolicy, frameQualityScore, frameWeights, regionalWeights
from yor.pipeline.context import JobContext, StageError
from yor.pipeline.planner import imageExtensions, videoExtensions
from yor.selection.keyframes import KeyframeCandidates, SelectionConfig, imageEmbedding, selectKeyframes, uniformSelection

maxUploadBytes = 20 * 1024**3


# Originals are preserved byte-for-byte (hard link when possible) before anything else touches them
def validateAndPreserve(ctx: JobContext, inputs: list[Path]) -> dict:
    originalDir = ctx.path("observations", "original", ".keep").parent
    images, videos, rejected = [], [], []
    for source in inputs:
        source = Path(source)
        if not source.exists():
            raise StageError("validation", f"input not found: {source}")
        if source.stat().st_size > maxUploadBytes:
            raise StageError("validation", f"{source.name} exceeds {maxUploadBytes} bytes")
        suffix = source.suffix.lower()
        target = originalDir / source.name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        if suffix in imageExtensions:
            probe = cv2.imread(str(target), cv2.IMREAD_REDUCED_GRAYSCALE_8)
            if probe is None:
                rejected.append({"file": source.name, "reason": "image could not be decoded"})
                continue
            images.append(target.name)
        elif suffix in videoExtensions:
            videos.append(target.name)
        else:
            rejected.append({"file": source.name, "reason": f"unsupported type {suffix}"})
    if not images and not videos:
        raise StageError("validation", "no decodable images or videos", "upload JPEG/PNG images or MP4/MOV video")
    return {"images": images, "videos": videos, "rejected": rejected}


# Normalizes EXIF orientation and caps resolution so downstream stages see upright, bounded images
def prepareImages(ctx: JobContext, names: list[str], maxLongSide: int | None) -> list[str]:
    from PIL import Image, ImageOps

    outputDir = ctx.path("observations", "extracted", ".keep").parent
    prepared = []
    for index, name in enumerate(names):
        target = outputDir / f"img_{index:06d}.jpg"
        if not target.exists():
            with Image.open(ctx.workDir / "observations" / "original" / name) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                if maxLongSide and max(image.size) > maxLongSide:
                    image.thumbnail((maxLongSide, maxLongSide), Image.LANCZOS)
                image.save(target, quality=95)
        prepared.append(target.name)
        ctx.progress("preprocessing", (index + 1) / len(names))
    # Prepared names drop the originals (and any timestamps in them); keep the mapping for evaluation and provenance
    (outputDir / "names.json").write_text(json.dumps(dict(zip(prepared, names)), indent=1))
    return prepared


def analyzeObservations(ctx: JobContext, frameDir: Path, names: list[str], config: dict) -> dict:
    table = FrameFeatureTable.empty(names)
    hashes, embeddings, costs = [], [], []
    previousThumb = None
    for i, name in enumerate(names):
        image = cv2.imread(str(frameDir / name))
        table.values[i, :8] = measureQuality(image).toVector()
        hashes.append(perceptualHash(image))
        embeddings.append(imageEmbedding(image))
        costs.append(image.shape[0] * image.shape[1] / 1e6)
        thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (96, 72)).astype(np.float32)
        if previousThumb is not None:
            table.values[i, table.names.index("photometricChange")] = float(np.mean(np.abs(thumb - previousThumb)) / 255)
        previousThumb = thumb
        if i % 10 == 0:
            ctx.progress("anomaly", 0.7 * (i + 1) / len(names), f"measured {i + 1}/{len(names)} observations")
    np.save(ctx.path("anomaly", "embeddings.npy"), np.array(embeddings))
    np.save(ctx.path("anomaly", "hashes.npy"), np.array(hashes))
    np.save(ctx.path("anomaly", "features.npy"), table.values)
    return scoreAnomalies(ctx, table, hashes, np.array(costs), config, "anomaly/frame_scores.json")


def scoreAnomalies(ctx: JobContext, table: FrameFeatureTable, hashes: list[np.ndarray] | None, costs: np.ndarray, config: dict, outputName: str) -> dict:
    anomalyConfig = config["anomaly"]
    count = len(table.frameIds)
    if not anomalyConfig.get("enabled", True):
        weights = np.ones(count)
        payload = {"enabled": False, "frames": [{"id": f, "weight": 1.0} for f in table.frameIds]}
        ctx.path(*outputName.split("/")).write_text(json.dumps(payload, indent=1))
        return {"weights": weights.tolist(), "hardReject": [False] * count, "scores": [0.0] * count, "costs": costs.tolist()}
    results = []
    if "heuristic" in anomalyConfig["detectors"]:
        results.append(HeuristicDetector(perceptualHashes=hashes).score(table))
    if "mahalanobis" in anomalyConfig["detectors"] and count >= 4:
        results.append(MahalanobisDetector(seed=config["seed"]).score(table))
    if "isolationForest" in anomalyConfig["detectors"] and count >= 8:
        results.append(IsolationForestDetector(seed=config["seed"]).score(table))
    combined = combineScores(results)
    hard = results[0].hardReject if results and results[0].hardReject is not None else np.zeros(count, bool)
    # Never hard-reject everything: keep the best half if heuristics flag the whole set
    if hard.all():
        hard = combined > np.median(combined)
    policy = RejectionPolicy(anomalyConfig["rejection"], anomalyConfig["softLambda"])
    weights = frameWeights(combined, policy, hard)
    frames = []
    for i, frameId in enumerate(table.frameIds):
        frames.append({
            "id": frameId, "combinedScore": float(combined[i]), "weight": float(weights[i]), "hardRejected": bool(hard[i]),
            "detectorScores": {r.method: float(r.scores[i]) for r in results},
            "explanations": sorted({reason for r in results for reason in (r.reasons[i] if i < len(r.reasons) else [])}),
            "features": {n: (None if not np.isfinite(v) else float(v)) for n, v in zip(table.names, table.values[i])},
        })
    ctx.path(*outputName.split("/")).write_text(json.dumps({"enabled": True, "policy": policy.__dict__, "frames": frames}, indent=1))
    return {"weights": weights.tolist(), "hardReject": hard.tolist(), "scores": combined.tolist(), "costs": costs.tolist()}


def selectObservations(ctx: JobContext, names: list[str], anomaly: dict, config: dict) -> dict:
    embeddings = np.load(ctx.workDir / "anomaly" / "embeddings.npy")
    features = np.load(ctx.workDir / "anomaly" / "features.npy")
    quality = frameQualityScore(features[:, 0], features[:, 4], features[:, 5])
    selection = config["selection"]
    candidates = KeyframeCandidates(names, quality, np.array(anomaly["scores"]), embeddings, np.array(anomaly["costs"]), hardRejected=np.array(anomaly["hardReject"]))
    selectionConfig = SelectionConfig(mode=selection.get("mode", "adaptive"), count=selection.get("count"), minUtility=selection.get("minUtility", 0.1), maxCount=selection.get("maxCount"), seed=config["seed"])
    if selectionConfig.mode == "all":
        chosen = [i for i, rejected in enumerate(anomaly["hardReject"]) if not rejected]
        utilities, rejectedReasons = [], {i: "hard-rejected" for i, r in enumerate(anomaly["hardReject"]) if r}
    elif selectionConfig.mode == "uniform":
        # Baseline for ablations: evenly spaced in capture order, ignoring quality and anomaly scores
        chosen = uniformSelection(len(names), selectionConfig.count or selectionConfig.maxCount or len(names))
        utilities, rejectedReasons = [], {}
    else:
        result = selectKeyframes(candidates, selectionConfig)
        chosen, utilities, rejectedReasons = sorted(result.selectedIndices), result.utilities, result.rejectedReasons
    if len(chosen) < 2 and len(names) >= 2:
        chosen = sorted(set(chosen) | set(np.argsort(-quality)[:2].tolist()))
    selectedNames = [names[i] for i in chosen]
    selectedDir = ctx.path("observations", "selected", ".keep").parent
    for name in selectedNames:
        target = selectedDir / name
        if not target.exists():
            try:
                os.link(ctx.workDir / "observations" / "extracted" / name, target)
            except OSError:
                shutil.copy2(ctx.workDir / "observations" / "extracted" / name, target)
    for name in selectedNames:
        ctx.addArtifact("frame-selected", selectedDir / name, "keyframe-selection")
    payload = {"mode": selectionConfig.mode, "selected": selectedNames, "utilities": utilities, "rejected": {names[i]: why for i, why in rejectedReasons.items()}, "candidateCount": len(names)}
    ctx.path("selection", "selection.json").write_text(json.dumps(payload, indent=1, default=float))
    return {"selected": selectedNames, "candidateCount": len(names)}


# Regional weights for the selected frames, computed against their temporal neighbours in the selected sequence
def regionalReliability(ctx: JobContext, frameDir: Path, names: list[str], frameWeightsByName: dict[str, float], masks: dict[str, np.ndarray] | None = None, chunk: int = 64) -> dict[str, list[float]]:
    rows = cols = 4
    output: dict[str, list[float]] = {}
    for start in range(0, len(names), chunk):
        window = names[max(0, start - 2):start + chunk + 2]
        images = [cv2.imread(str(frameDir / n)) for n in window]
        analysis = analyzeRegions(images, [masks.get(n) for n in window] if masks else None, rows, cols)
        logSharpness = np.log1p(analysis.sharpness.mean(axis=1))
        quality = np.array([frameWeightsByName.get(n, 1.0) for n in window]) * frameQualityScore(logSharpness, np.zeros(len(window)), analysis.exposureBad.mean(axis=1))
        weights = regionalWeights(quality, analysis.visibility, analysis.anomaly)
        for i, name in enumerate(window):
            if name in names[start:start + chunk]:
                output[name] = weights[i].tolist()
        ctx.progress("anomaly", min(1.0, (start + chunk) / len(names)), "regional reliability")
    ctx.path("anomaly", "regional_weights.json").write_text(json.dumps({"grid": [rows, cols], "weights": output}, indent=1))
    return output
