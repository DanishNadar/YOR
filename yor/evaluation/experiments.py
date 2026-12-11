from __future__ import annotations

import csv
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from yor.evaluation.corruptions import corruptionRegistry


# Corrupts a seeded subset of images into a separate directory; originals are never modified
def corruptInputs(files: list[Path], outputDir: Path, spec: dict, seed: int) -> tuple[list[Path], list[str]]:
    outputDir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    count = len(files)
    affected = set(rng.choice(count, int(round(spec.get("fraction", 0.2) * count)), replace=False).tolist()) if spec.get("type") != "dropFrames" else set()
    keep = range(count)
    if spec.get("type") == "dropFrames":
        from yor.evaluation.corruptions import dropFrames

        keep = dropFrames(count, spec.get("fraction", 0.2), seed).tolist()
    result, corrupted = [], []
    for index in keep:
        source = files[index]
        target = outputDir / source.name
        if index in affected:
            image = cv2.imread(str(source))
            cv2.imwrite(str(target), corruptionRegistry[spec["type"]](image, spec.get("severity", 0.5), seed + index))
            corrupted.append(source.name)
        else:
            shutil.copy2(source, target)
        result.append(target)
    return result, corrupted


def environmentRecord() -> dict:
    import importlib.metadata as metadata

    packages = {}
    for name in ("torch", "opencv-python-headless", "open3d", "pycolmap", "mediapipe", "numpy", "scikit-learn", "trimesh"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    from yor.models.registry import modelSpecs

    return {"platform": platform.platform(), "python": platform.python_version(), "machine": platform.machine(), "packages": packages, "modelRevisions": {m: s.weightsRevision or s.sourceRevision for m, s in modelSpecs.items()}}


# Similarity from estimated to ground-truth cameras (centres plus a point along each optical axis), matched by keyframe timestamp
def cameraAlignment(estimatedCameras: Path, referenceCameras: Path) -> tuple[np.ndarray, dict] | None:
    import re

    from yor.core.cameras import umeyamaAlignment

    if not estimatedCameras.exists() or not referenceCameras.exists():
        return None
    truth = json.loads(referenceCameras.read_text()).get("frames", [])
    centres, eyes, estimatedForward, trueForward, distances = [], [], [], [], []
    for name, camera in json.loads(estimatedCameras.read_text()).items():
        match = re.search(r"_(\d+)ms", name)
        if not match or not truth:
            continue
        frame = min(truth, key=lambda f: abs(f["timestampMs"] - int(match.group(1))))
        eye, toTarget = np.array(frame["eye"], float), np.array(frame["target"], float) - np.array(frame["eye"], float)
        centres.append(camera["center"])
        eyes.append(eye)
        estimatedForward.append(np.array(camera["rotation"]).T @ np.array([0.0, 0.0, 1.0]))
        trueForward.append(toTarget / np.linalg.norm(toTarget))
        distances.append(np.linalg.norm(toTarget))
    if len(centres) < 3:
        return None
    centres, eyes, estimatedForward, trueForward, distances = map(np.array, (centres, eyes, estimatedForward, trueForward, distances))
    scale, rotation, translation = umeyamaAlignment(centres, eyes, withScale=True)
    for _ in range(3):
        source = np.vstack([centres, centres + estimatedForward * (distances / scale)[:, None]])
        target = np.vstack([eyes, eyes + trueForward * distances[:, None]])
        scale, rotation, translation = umeyamaAlignment(source, target, withScale=True)
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = translation
    centreError = np.linalg.norm(centres @ transform[:3, :3].T + translation - eyes, axis=1)
    angleError = np.degrees(np.arccos(np.clip(((estimatedForward @ rotation.T) * trueForward).sum(1), -1.0, 1.0)))
    return transform, {"cameras": len(centres), "scale": float(scale), "cameraCentreRmse": float(np.sqrt((centreError ** 2).mean())), "meanViewAngleErrorDeg": float(angleError.mean())}


def compareToReference(meshPath: Path, referencePath: Path, thresholds: list[float], cameraPaths: tuple[Path, Path] | None = None) -> dict:
    import trimesh

    from yor.core.representation import GeometryBundle
    from yor.evaluation.metrics import compareGeometry
    from yor.pipeline.progressive import alignPrior

    predicted = GeometryBundle.load(meshPath)
    reference = trimesh.load(referencePath, force="mesh")
    referenceBundle = GeometryBundle(reference.vertices, reference.faces)
    aligned = cameraAlignment(*cameraPaths) if cameraPaths else None
    if aligned is not None:
        transform, details = aligned
        alignment = {"method": "Umeyama similarity on ground-truth cameras (centres + optical axes), no ICP", **details, "note": "camera-based, so surface errors include SfM pose error; recall is bounded by the part of the reference the capture saw"}
    else:
        transform, fitness = alignPrior(predicted, referenceBundle)
        alignment = {"method": "scale-aware ICP (similarity)", "fitness": fitness, "note": "scale is aligned, so these are shape errors in reference units"}
    positions = predicted.positions @ transform[:3, :3].T + transform[:3, 3]
    metrics = compareGeometry(positions, predicted.faces, referenceBundle.positions, referenceBundle.faces, thresholds)
    metrics["alignment"] = alignment
    return metrics


def runExperiment(config: Path | dict) -> dict:
    from yor.pipeline.context import JobContext
    from yor.pipeline.modes import runPipeline
    from yor.pipeline.profiles import deepMerge, resolveConfig

    spec = yaml.safe_load(Path(config).read_text()) if not isinstance(config, dict) else config
    name = spec["name"]
    outputRoot = Path(spec.get("output", "runs/experiments")) / name
    outputRoot.mkdir(parents=True, exist_ok=True)
    dataset = spec["dataset"]
    inputDir = Path(dataset["path"])
    files = sorted(p for p in inputDir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".mp4", ".mov"}) if inputDir.is_dir() else [inputDir]
    base = spec.get("base", {})
    rows: list[dict[str, Any]] = []
    for variant in spec["variants"]:
        for seed in spec.get("seeds", [0]):
            runId = f"{variant['name']}-seed{seed}"
            runDir = outputRoot / runId
            inputs, corrupted = files, []
            if variant.get("corruption"):
                inputs, corrupted = corruptInputs(files, runDir / "corrupted_inputs", variant["corruption"], seed)
            overrides = deepMerge(base.get("overrides", {}), variant.get("overrides", {}))
            overrides["seed"] = seed
            resolved = resolveConfig(variant.get("profile", base.get("profile", "fast")), variant.get("objective", base.get("objective", "research")), overrides)
            context = JobContext(runDir / "run", runId, resolved)
            started = time.perf_counter()
            row: dict[str, Any] = {"variant": variant["name"], "seed": seed, "corrupted": len(corrupted)}
            try:
                summary = runPipeline(variant.get("mode", base.get("mode", "multi-image")), inputs, context)
                result = summary["result"]
                row.update({"status": "ok", "wallSeconds": time.perf_counter() - started})
                if "sfm" in result:
                    row.update({f"sfm.{k}": v for k, v in result["sfm"].items() if not isinstance(v, list)})
                if "giy" in result:
                    row.update({"giyProxy": result["giy"]["giy"], "coverage": result["giy"]["coverageGain"]})
                row["peakRssBytes"] = max((s.get("peakRssBytes") or 0) for s in summary["stages"])
                row["storageBytes"] = sum(p.stat().st_size for p in (runDir / "run").rglob("*") if p.is_file())
                if spec.get("reference"):
                    meshes = sorted((runDir / "run" / "meshes").glob("*_optimized.npz"))
                    if meshes:
                        cameraPaths = (runDir / "run" / "poses" / "cameras.json", Path(spec["referenceCameras"])) if spec.get("referenceCameras") else None
                        comparison = compareToReference(meshes[0], Path(spec["reference"]), spec.get("thresholds", [0.01, 0.02, 0.05]), cameraPaths)
                        row.update({"chamferL1": comparison["chamferL1"], "hausdorff": comparison["hausdorff"], "alignment": comparison["alignment"]["method"]})
                        row.update({f"fScore@{f['threshold']}": f["fScore"] for f in comparison["fScores"]})
                        row.update({f"precision@{f['threshold']}": f["precision"] for f in comparison["fScores"]})
                        if "cameraCentreRmse" in comparison["alignment"]:
                            row["cameraCentreRmse"] = comparison["alignment"]["cameraCentreRmse"]
            except Exception as error:
                row.update({"status": "failed", "error": f"{type(error).__name__}: {error}", "wallSeconds": time.perf_counter() - started})
            rows.append(row)
            (outputRoot / "results.json").write_text(json.dumps({"spec": spec, "environment": environmentRecord(), "rows": rows}, indent=1, default=str))
    columns = sorted({k for row in rows for k in row})
    with open(outputRoot / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return {"name": name, "rows": rows, "output": str(outputRoot)}
