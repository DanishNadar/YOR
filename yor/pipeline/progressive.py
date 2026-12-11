from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from yor.core.representation import GeometryBundle, Provenance
from yor.pipeline.context import JobContext
from yor.pipeline.planner import imageExtensions, videoExtensions


def latestMesh(runDir: Path) -> GeometryBundle | None:
    for name in ("reconstruction_optimized.npz", "face_optimized.npz", "object_optimized.npz", "progressive_fused.npz", "dense_raw.npz", "raw.npz"):
        path = runDir / "meshes" / name
        if path.exists():
            return GeometryBundle.load(path)
    return None


# Scale-aware ICP from several initial rotations; the prior has arbitrary pose and scale relative to SfM
def alignPrior(prior: GeometryBundle, target: GeometryBundle, seed: int = 0) -> tuple[np.ndarray, float]:
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    def toCloud(points: np.ndarray):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
        return cloud

    rng = np.random.default_rng(seed)
    source = prior.positions[rng.choice(prior.count, min(prior.count, 20000), replace=False)]
    goal = target.positions[rng.choice(target.count, min(target.count, 20000), replace=False)]
    sourceCenter, goalCenter = source.mean(0), goal.mean(0)
    scale = np.sqrt(((goal - goalCenter) ** 2).sum(1).mean() / max(((source - sourceCenter) ** 2).sum(1).mean(), 1e-12))
    threshold = 0.05 * np.linalg.norm(goal.max(0) - goal.min(0))
    best = (None, -1.0, np.inf)
    for rotation in Rotation.create_group("O").as_matrix():
        initial = np.eye(4)
        initial[:3, :3] = scale * rotation
        initial[:3, 3] = goalCenter - scale * rotation @ sourceCenter
        result = o3d.pipelines.registration.registration_icp(
            toCloud(source), toCloud(goal), threshold, initial,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60),
        )
        if result.fitness > best[1] or (result.fitness == best[1] and result.inlier_rmse < best[2]):
            best = (np.asarray(result.transformation), result.fitness, result.inlier_rmse)
    return best[0], float(best[1])


# Observation-backed surface replaces prior/generative surface wherever measured evidence exists nearby
def fuseWithPrior(measured: GeometryBundle, prior: GeometryBundle, transform: np.ndarray, replaceRadiusFactor: float = 3.0) -> tuple[GeometryBundle, dict]:
    priorPositions = prior.positions.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    tree = cKDTree(measured.positions)
    spacing = float(np.median(tree.query(measured.positions, k=2)[0][:, 1]))
    distance, _ = tree.query(priorPositions)
    keepPrior = distance > replaceRadiusFactor * spacing
    keepFaces = keepPrior[prior.faces].all(axis=1) if prior.isMesh else np.zeros(0, bool)
    used = np.unique(prior.faces[keepFaces]) if prior.isMesh else np.flatnonzero(keepPrior)
    remap = -np.ones(prior.count, np.int64)
    remap[used] = np.arange(len(used)) + measured.count
    positions = np.vstack([measured.positions, priorPositions[used]])
    faces = np.vstack([measured.faces, remap[prior.faces[keepFaces]]]) if prior.isMesh else measured.faces
    attributes = {}
    priorProvenance = prior.get("provenance") if prior.get("provenance") is not None else np.full(prior.count, int(Provenance.GENERATIVE), np.uint8)
    measuredProvenance = measured.get("provenance") if measured.get("provenance") is not None else np.full(measured.count, int(Provenance.MULTIVIEW_ESTIMATED), np.uint8)
    attributes["provenance"] = np.concatenate([measuredProvenance, priorProvenance[used]])
    measuredConfidence = measured.get("confidence") if measured.get("confidence") is not None else np.full(measured.count, 0.8)
    priorConfidence = prior.get("confidence") if prior.get("confidence") is not None else np.full(prior.count, 0.2)
    attributes["confidence"] = np.concatenate([measuredConfidence, priorConfidence[used] * 0.5])
    if measured.get("colors") is not None and prior.get("colors") is not None:
        attributes["colors"] = np.concatenate([measured.get("colors"), prior.get("colors")[used]])
    fused = GeometryBundle(positions, faces, attributes, measured.coordinateFrame, measured.units, measured.metricCalibrated, measured.scaleSource, sorted(set(measured.modelRegistry + prior.modelRegistry)), {"progressive": True})
    stats = {"priorVerticesReplaced": int((~keepPrior).sum()), "priorVerticesRetained": int(len(used)), "measuredVertices": measured.count, "replaceRadius": replaceRadiusFactor * spacing}
    return fused, stats


def runProgressive(ctx: JobContext, inputs: list[Path], previousRunDir: Path | None) -> dict:
    from yor.pipeline.modes import exportStage, runMultiImage, runSingleView, runVideo

    images = [p for p in inputs if p.suffix.lower() in imageExtensions]
    videos = [p for p in inputs if p.suffix.lower() in videoExtensions]
    if videos:
        result = runVideo(ctx, inputs)
    elif len(images) >= 2:
        result = runMultiImage(ctx, inputs)
    else:
        result = runSingleView(ctx, inputs)
        return {"mode": "progressive", "jobId": ctx.jobId, "config": ctx.config, "result": {"stage": "initial-prior", **result}, "stages": ctx.stageSummary()}
    prior = latestMesh(previousRunDir) if previousRunDir else None
    measured = latestMesh(ctx.workDir)
    if prior is None or measured is None:
        return {"mode": "progressive", "jobId": ctx.jobId, "config": ctx.config, "result": {"stage": "observation-only", **result}, "stages": ctx.stageSummary()}

    def fuse() -> dict:
        transform, fitness = alignPrior(prior, measured, ctx.config["seed"])
        if fitness < 0.3:
            return {"fused": False, "reason": f"prior alignment fitness {fitness:.2f} too low; prior discarded rather than risk misregistration"}
        fused, stats = fuseWithPrior(measured, prior, transform)
        fused.save(ctx.path("meshes", "progressive_fused.npz"))
        exportStage(ctx, fused, "progressive_fused", ["glb", "ply"], "progressive-fusion")
        ctx.path("metrics", "progressive.json").write_text(json.dumps({"alignmentFitness": fitness, **stats, "provenance": fused.provenanceHistogram()}, indent=1))
        return {"fused": True, "alignmentFitness": fitness, **stats}

    fusion = ctx.runStage("progressive-fusion", fuse)
    return {"mode": "progressive", "jobId": ctx.jobId, "config": ctx.config, "result": {**result, "progressive": fusion}, "stages": ctx.stageSummary()}
