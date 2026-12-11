from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from yor.anomaly.features import FrameFeatureTable
from yor.anomaly.weights import sampleRegionWeight
from yor.core.cameras import angularDistanceDeg
from yor.core.representation import GeometryBundle, Provenance, Units
from yor.pipeline.context import JobContext, StageError
from yor.pipeline.observations import analyzeObservations, prepareImages, regionalReliability, scoreAnomalies, selectObservations, validateAndPreserve
from yor.reconstruction.export import exportMesh, exportPointCloud


def exportStage(ctx: JobContext, mesh: GeometryBundle, name: str, formats: list[str], stage: str = "export") -> list[str]:
    paths = exportMesh(mesh, ctx.path("meshes", name), formats)
    for path in paths:
        ctx.addArtifact("mesh" if path.suffix != ".json" else "mesh-summary", path, stage, variant=name, format=path.suffix[1:])
    return [str(p) for p in paths]


def finishMesh(ctx: JobContext, mesh: GeometryBundle, baseName: str) -> dict:
    from yor.fusion.completion import measuredOnlyMesh
    from yor.reconstruction.fabrication import cleanMesh, decimate, makeWatertight, printabilityReport, smooth

    meshConfig = ctx.config["mesh"]
    outputs: dict = {}

    def optimize() -> dict:
        cleaned, stats = cleanMesh(mesh)
        if meshConfig.get("targetFaces"):
            cleaned = decimate(cleaned, meshConfig["targetFaces"])
        if meshConfig.get("smoothIterations"):
            cleaned = smooth(cleaned, meshConfig["smoothIterations"])
        cleaned.save(ctx.path("meshes", f"{baseName}_optimized.npz"))
        return {"cleanup": stats, "faces": int(len(cleaned.faces))}

    outputs["optimize"] = ctx.runStage("mesh-optimization", optimize)
    optimized = GeometryBundle.load(ctx.workDir / "meshes" / f"{baseName}_optimized.npz")
    variants = {baseName: optimized}

    def complete() -> dict:
        if not meshConfig.get("watertight"):
            return {"completed": False, "reason": "objective does not require a closed surface"}
        closed = makeWatertight(optimized)
        closed.save(ctx.path("meshes", f"{baseName}_completed.npz"))
        return {"completed": True, "provenance": closed.provenanceHistogram()}

    completion = ctx.runStage("completion", complete)
    if completion.get("completed"):
        variants[f"{baseName}_completed"] = GeometryBundle.load(ctx.workDir / "meshes" / f"{baseName}_completed.npz")
        provenance = optimized.get("provenance")
        if provenance is not None and np.isin(provenance, [int(p) for p in Provenance if p.isObserved]).any():
            try:
                variants[f"{baseName}_measured_only"] = measuredOnlyMesh(optimized)
            except ValueError:
                pass

    def validate() -> dict:
        reports = {}
        for name, variant in variants.items():
            report = printabilityReport(variant, checkSelfIntersection=len(variant.faces) < 400000)
            reports[name] = report.asDict()
        ctx.path("metrics", "printability.json").write_text(json.dumps(reports, indent=1, default=float))
        return {"printReady": {n: r["printReady"] for n, r in reports.items()}}

    outputs["validation"] = ctx.runStage("mesh-validation", validate)
    ctx.addArtifact("printability-report", ctx.workDir / "metrics" / "printability.json", "mesh-validation")
    outputs["exports"] = ctx.runStage("export", lambda: {name: exportStage(ctx, variant, name, ctx.config["export"]["formats"]) for name, variant in variants.items()})
    return outputs


def runSingleView(ctx: JobContext, inputs: list[Path]) -> dict:
    from PIL import Image

    from yor.models.adapters.triposr import TripoSrInput
    from yor.models.registry import availability, getAdapter, modelSpecs

    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if len(validated["images"]) != 1:
        raise StageError("validation", f"single-view mode needs exactly one image, got {len(validated['images'])}", "use multi-image mode for several photos")
    imagePath = ctx.workDir / "observations" / "original" / validated["images"][0]

    def inference() -> dict:
        ctx.progress("reconstruction", None, "running TripoSR (no reliable percentage available)")
        adapter = getAdapter("triposr")
        bundle, info = adapter.run(TripoSrInput(Image.open(imagePath), resolution=ctx.config["triposr"]["resolution"]))
        info["prepared"].save(ctx.path("masks", "prepared_input.png"))
        cv2.imwrite(str(ctx.path("masks", "foreground.png")), info["mask"].astype(np.uint8) * 255)
        bundle.metadata.pop("preparedImage", None)
        scaleNote = "unknown"
        if availability(modelSpecs["moge2-vits"])["available"]:
            scaleNote = estimateObjectScale(ctx, bundle, imagePath, info["mask"])
        bundle.save(ctx.path("meshes", "raw.npz"))
        ctx.addArtifact("mask", ctx.workDir / "masks" / "foreground.png", "reconstruction")
        return {"timings": {k: v for k, v in info.items() if k.endswith("Seconds")}, "geometry": bundle.summary(), "scale": scaleNote}

    inferred = ctx.runStage("reconstruction", inference)
    mesh = GeometryBundle.load(ctx.workDir / "meshes" / "raw.npz")
    return {"inference": inferred, **finishMesh(ctx, mesh, "object")}


# Monocular depth constraint: MoGe's metric pointmap of the masked object sets an estimated physical size (never "calibrated")
def estimateObjectScale(ctx: JobContext, bundle: GeometryBundle, imagePath: Path, mask: np.ndarray) -> str:
    from yor.models.registry import getAdapter

    image = cv2.cvtColor(cv2.imread(str(imagePath)), cv2.COLOR_BGR2RGB)
    scene = getAdapter("moge2-vits").run(image, resolutionLevel=ctx.config["moge"]["resolutionLevel"], maxSide=ctx.config["moge"]["maxSide"])
    objectMask = cv2.resize(mask.astype(np.uint8), (scene.mask.shape[1], scene.mask.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    # TripoSR recentres/rescales the foreground, so the mask only applies when it covers the original framing
    if objectMask.shape != scene.mask.shape or objectMask.mean() < 0.01:
        return "skipped: foreground mask unusable"
    pointMap = np.full(scene.mask.shape + (3,), np.nan)
    pointMap[scene.mask] = scene.points.positions
    objectPoints = pointMap[objectMask & scene.mask]
    objectPoints = objectPoints[np.isfinite(objectPoints).all(axis=1)]
    if len(objectPoints) < 100:
        return "skipped: too few object pixels with depth"
    visibleHeight = np.percentile(objectPoints[:, 1], 98) - np.percentile(objectPoints[:, 1], 2)
    meshHeight = np.ptp(bundle.positions[:, 2])
    if meshHeight <= 0 or visibleHeight <= 0:
        return "skipped: degenerate extent"
    scale = float(visibleHeight / meshHeight)
    bundle.positions = bundle.positions * scale
    bundle.units = Units.METER
    bundle.metricCalibrated = False
    bundle.scaleSource = f"estimated from MoGe-2 monocular metric depth (height {visibleHeight:.3f} m); not calibrated"
    return bundle.scaleSource


def runScene(ctx: JobContext, inputs: list[Path]) -> dict:
    from yor.models.registry import getAdapter

    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if len(validated["images"]) != 1:
        raise StageError("validation", "scene mode needs exactly one image")
    imagePath = ctx.workDir / "observations" / "original" / validated["images"][0]

    def depth() -> dict:
        ctx.progress("depth", None, "running MoGe-2")
        image = cv2.cvtColor(cv2.imread(str(imagePath)), cv2.COLOR_BGR2RGB)
        modelId = ctx.config.get("sceneModel", "moge2-vits")
        scene = getAdapter(modelId).run(image, ctx.config["moge"]["resolutionLevel"], ctx.config["moge"]["maxSide"])
        np.savez_compressed(ctx.path("depth", "depth.npz"), depth=scene.depth, mask=scene.mask, normals=scene.normals if scene.normals is not None else np.zeros(0))
        visual = np.nan_to_num(scene.depth, nan=0)
        visual = (255 * (1 - visual / max(np.nanpercentile(scene.depth, 99), 1e-6))).clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(ctx.path("depth", "depth_preview.png")), cv2.applyColorMap(visual, cv2.COLORMAP_TURBO))
        ctx.path("calibration", "intrinsics.json").write_text(json.dumps(scene.intrinsics.__dict__, default=float))
        scene.points.save(ctx.path("pointclouds", "scene.npz"))
        exportPointCloud(scene.points, ctx.path("pointclouds", "scene.ply"))
        mesh = gridMeshFromPointMap(scene.depth, scene.points, scene.mask)
        mesh.save(ctx.path("meshes", "scene_surface.npz"))
        for kind, path in [("depth", ctx.workDir / "depth" / "depth.npz"), ("depth-preview", ctx.workDir / "depth" / "depth_preview.png"), ("pointcloud", ctx.workDir / "pointclouds" / "scene.ply"), ("calibration", ctx.workDir / "calibration" / "intrinsics.json")]:
            ctx.addArtifact(kind, path, "depth")
        return {"timings": scene.timings, "points": scene.points.count, "meshFaces": int(len(mesh.faces)), "note": "visible surfaces only; occluded geometry is not inferred"}

    result = ctx.runStage("depth", depth)
    mesh = GeometryBundle.load(ctx.workDir / "meshes" / "scene_surface.npz")
    exports = ctx.runStage("export", lambda: {"scene_surface": exportStage(ctx, mesh, "scene_surface", [f for f in ctx.config["export"]["formats"] if f in ("glb", "ply", "obj")] or ["glb"])})
    return {"depth": result, "exports": exports}


# Triangulates the pixel grid, dropping triangles across depth discontinuities; deliberately not watertight
def gridMeshFromPointMap(depth: np.ndarray, points: GeometryBundle, mask: np.ndarray, step: int = 2, maxRelativeJump: float = 0.04) -> GeometryBundle:
    height, width = depth.shape
    indexMap = -np.ones((height, width), np.int64)
    indexMap[mask] = np.arange(mask.sum())
    sub = indexMap[::step, ::step]
    subDepth = np.where(mask, depth, np.nan)[::step, ::step]
    a, b, c, d = sub[:-1, :-1], sub[:-1, 1:], sub[1:, :-1], sub[1:, 1:]
    da, db, dc, dd = subDepth[:-1, :-1], subDepth[:-1, 1:], subDepth[1:, :-1], subDepth[1:, 1:]
    stack = np.stack([da, db, dc, dd])
    spread = (np.nanmax(stack, 0) - np.nanmin(stack, 0)) / np.nanmin(stack, 0)
    valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0) & (spread < maxRelativeJump)
    faces = np.concatenate([np.stack([a[valid], c[valid], b[valid]], 1), np.stack([b[valid], c[valid], d[valid]], 1)])
    used = np.unique(faces)
    remap = -np.ones(points.count, np.int64)
    remap[used] = np.arange(len(used))
    mesh = GeometryBundle(points.positions[used], remap[faces], {k: v[used] for k, v in points.attributes.items()}, points.coordinateFrame, points.units, points.metricCalibrated, points.scaleSource, list(points.modelRegistry), {**points.metadata, "surface": "pointmap grid, discontinuities removed"})
    return mesh


def multiViewCore(ctx: JobContext, frameNames: list[str], ordered: bool, faceMode: bool = False) -> dict:
    from yor.reconstruction.dense import DenseConfig, denseReconstruct
    from yor.reconstruction.sfm import SfmConfig, runSfm, writeCameras

    frameDir = ctx.workDir / "observations" / "extracted"
    anomaly = ctx.runStage("anomaly", lambda: analyzeObservations(ctx, frameDir, frameNames, ctx.config))
    ctx.addArtifact("anomaly-scores", ctx.workDir / "anomaly" / "frame_scores.json", "anomaly")
    selection = ctx.runStage("keyframe-selection", lambda: selectObservations(ctx, frameNames, anomaly, ctx.config))
    ctx.addArtifact("selection", ctx.workDir / "selection" / "selection.json", "keyframe-selection")
    selected = selection["selected"]
    masks: dict[str, np.ndarray] = {}
    if faceMode:
        semantics = ctx.runStage("semantics", lambda: faceSemantics(ctx, frameDir, selected))
        masks = {n: cv2.imread(str(ctx.workDir / "masks" / f"{Path(n).stem}_face.png"), cv2.IMREAD_GRAYSCALE) > 0 for n in semantics["withFace"]}
    selectedDir = ctx.workDir / "observations" / "selected"

    def poses() -> dict:
        ctx.progress("camera-poses", None, "COLMAP feature extraction, matching and incremental mapping")
        sfmConfig = SfmConfig(**{k: v for k, v in ctx.config["sfm"].items() if k in SfmConfig.__dataclass_fields__}, seed=ctx.config["seed"])
        result = runSfm(selectedDir, ctx.path("sfm", ".keep").parent, sfmConfig, selected, ordered=ordered, onStage=lambda s: ctx.progress("camera-poses", None, s))
        writeCameras(result, ctx.path("poses", "cameras.json"))
        result.points.save(ctx.path("pointclouds", "sparse.npz"))
        exportPointCloud(result.points, ctx.path("pointclouds", "sparse.ply"))
        ctx.addArtifact("cameras", ctx.workDir / "poses" / "cameras.json", "camera-poses")
        ctx.addArtifact("pointcloud", ctx.workDir / "pointclouds" / "sparse.ply", "camera-poses", variant="sparse")
        return result.summary()

    sfmSummary = ctx.runStage("camera-poses", poses)
    sfmResult = loadSfmResult(ctx, selected)
    geometric = ctx.runStage("geometric-anomaly", lambda: geometryConditionedAnomaly(ctx, sfmResult, selected))
    fiducial = ctx.runStage("fiducials", lambda: fiducialScale(ctx, sfmResult, selectedDir))
    frameWeightByName = dict(zip(geometric["frames"], geometric["weights"]))
    regional = ctx.runStage("regional-reliability", lambda: {"weights": regionalReliability(ctx, selectedDir, [n for n in selected if n in sfmResult.images], frameWeightByName, masks or None)} if ctx.config["anomaly"].get("regional", True) else {"weights": {}})

    def dense() -> dict:
        import pycolmap

        reconstruction = pycolmap.Reconstruction(sfmResult.modelPath)
        params = {img.name: list(reconstruction.cameras[img.camera_id].params) for img in reconstruction.images.values()}
        denseConfig = DenseConfig(**{k: v for k, v in ctx.config["dense"].items() if k in DenseConfig.__dataclass_fields__}, memoryBudgetBytes=ctx.config["memoryBudgetBytes"])

        def pixelWeights(name: str, shape: tuple[int, int]) -> np.ndarray:
            height, width = shape
            weights = np.full(shape, frameWeightByName.get(name, 1.0), np.float32)
            regionalGrid = regional["weights"].get(name)
            if regionalGrid is not None:
                v, u = np.mgrid[0:height, 0:width]
                weights *= sampleRegionWeight(np.array(regionalGrid), 4, 4, np.stack([u.ravel(), v.ravel()], 1), width, height).reshape(shape).astype(np.float32)
            if name in masks:
                mask = cv2.resize(masks[name].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                weights *= cv2.dilate(mask, np.ones((25, 25), np.uint8)).astype(np.float32)
            return weights

        mesh, stats = denseReconstruct(sfmResult, selectedDir, ctx.path("dense", ".keep").parent, denseConfig, params, pixelWeights, lambda a, b: ctx.progress("reconstruction", a / b, f"dense stereo view {a}/{b}"))
        if fiducial.get("scale"):
            mesh.positions = mesh.positions * fiducial["scale"]
            mesh.units, mesh.metricCalibrated, mesh.scaleSource = Units.MILLIMETER, True, fiducial["source"]
            # cameras.json stays in SfM units; viewers multiply camera centres by this factor
            mesh.metadata["cameraScale"] = float(fiducial["scale"])
        mesh.save(ctx.path("meshes", "dense_raw.npz"))
        for depthFile in sorted((ctx.workDir / "dense" / "depth").glob("*.npz")):
            ctx.addArtifact("depth", depthFile, "reconstruction")
        return {"faces": int(len(mesh.faces)), "voxelSize": stats["voxelSize"], "views": len(stats["views"])}

    denseSummary = ctx.runStage("reconstruction", dense)
    giy = ctx.runStage("information-yield", lambda: informationYield(ctx, sfmResult, len(selected)))
    mesh = GeometryBundle.load(ctx.workDir / "meshes" / "dense_raw.npz")
    if faceMode and mesh.metricCalibrated:
        ctx.runStage("bust", lambda: faceBust(ctx, sfmResult, mesh))
        mesh = GeometryBundle.load(ctx.workDir / "meshes" / "dense_raw.npz")
    finished = finishMesh(ctx, mesh, "face" if faceMode else "reconstruction")
    return {"sfm": sfmSummary, "geometricAnomaly": {k: v for k, v in geometric.items() if k != "weights"}, "fiducials": fiducial, "dense": denseSummary, "giy": giy, **finished}


def loadSfmResult(ctx: JobContext, names: list[str]):
    import pycolmap

    from yor.reconstruction.sfm import reconstructionToResult

    modelPath = ctx.workDir / "sfm" / "sparse" / "best"
    return reconstructionToResult(pycolmap.Reconstruction(modelPath), names, 0.0, "cached", modelPath)


# Second anomaly pass with geometric residuals, conditioned on expected viewpoint change between consecutive cameras
def geometryConditionedAnomaly(ctx: JobContext, sfmResult, selected: list[str]) -> dict:
    registered = [n for n in selected if n in sfmResult.images]
    features = np.load(ctx.workDir / "anomaly" / "features.npy")
    allFrames = json.loads((ctx.workDir / "anomaly" / "frame_scores.json").read_text())["frames"]
    rowByName = {frame["id"]: i for i, frame in enumerate(allFrames)}
    table = FrameFeatureTable(registered, np.stack([features[rowByName[n]] for n in registered]) if registered else np.zeros((0, features.shape[1])))
    meanObservations = np.mean([sfmResult.images[n].observations for n in registered]) if registered else 1
    previousRotation = None
    for i, name in enumerate(registered):
        image = sfmResult.images[name]
        table.values[i, table.names.index("reprojectionError")] = image.meanReprojectionError
        table.values[i, table.names.index("inlierRatio")] = min(1.0, image.observations / max(meanObservations, 1))
        if previousRotation is not None:
            table.values[i, table.names.index("viewpointDeltaDeg")] = angularDistanceDeg(image.pose.rotation, previousRotation)
        previousRotation = image.pose.rotation
    costs = np.ones(len(registered))
    result = scoreAnomalies(ctx, table, None, costs, ctx.config, "anomaly/geometric_scores.json") if len(registered) >= 2 else {"weights": [1.0] * len(registered), "scores": [0.0] * len(registered)}
    ctx.addArtifact("anomaly-scores", ctx.workDir / "anomaly" / "geometric_scores.json", "geometric-anomaly", variant="geometry-conditioned") if (ctx.workDir / "anomaly" / "geometric_scores.json").exists() else None
    return {"frames": registered, "weights": result["weights"], "unregistered": [n for n in selected if n not in sfmResult.images]}


def fiducialScale(ctx: JobContext, sfmResult, imageDir: Path) -> dict:
    from yor.fiducials.detection import detectAprilTags
    from yor.fiducials.scale import scaleFromMarkers

    config = ctx.config["fiducials"]
    if not config.get("enabled", True):
        return {"enabled": False}
    observations: dict[int, list] = {}
    detections = {}
    for name, image in sfmResult.images.items():
        found = detectAprilTags(cv2.imread(str(imageDir / name), cv2.IMREAD_GRAYSCALE))
        # COLMAP intrinsics are for the SfM image size, which equals the selected image size
        detections[name] = [{"id": d.markerId, "corners": d.corners.tolist(), "margin": d.decisionMargin} for d in found]
        for detection in found:
            observations.setdefault(detection.markerId, []).append((name, detection.corners))
    ctx.path("fiducials", "detections.json").write_text(json.dumps(detections, indent=1))
    ctx.addArtifact("fiducials", ctx.workDir / "fiducials" / "detections.json", "fiducials")
    markerSize = config.get("markerSizeMm")
    if not observations:
        return {"markers": 0, "scale": None, "reason": "no AprilTag 36h11 markers detected"}
    if not markerSize:
        return {"markers": len(observations), "scale": None, "reason": "markers found but fiducials.markerSizeMm not configured"}
    try:
        estimate = scaleFromMarkers(observations, {m: float(markerSize) for m in observations}, {n: i.intrinsics for n, i in sfmResult.images.items()}, {n: i.pose for n, i in sfmResult.images.items()})
    except ValueError as error:
        return {"markers": len(observations), "scale": None, "reason": str(error)}
    payload = {"markers": len(observations), "scale": estimate.scale if estimate.isReliable else None, "estimatedScale": estimate.scale, "relativeUncertainty": estimate.relativeUncertainty, "samples": estimate.samples, "residualsPx": estimate.residualsPx, "source": f"AprilTag 36h11, {markerSize} mm markers", "reliable": estimate.isReliable}
    ctx.path("calibration", "metric_scale.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload


def informationYield(ctx: JobContext, sfmResult, evaluated: int) -> dict:
    from yor.selection.giy import CostRecord, ReconstructionState, computeGiyProxy, poseUncertaintyProxy, viewSphereCoverage

    centers = np.array([i.pose.center for i in sfmResult.images.values()])
    center = np.median(sfmResult.points.positions, axis=0)
    tracks = sfmResult.points.get("observationCount")
    after = ReconstructionState(
        coverage=viewSphereCoverage(centers, center), meanResidualPx=sfmResult.meanReprojectionError,
        poseUncertainty=poseUncertaintyProxy(np.array([i.observations for i in sfmResult.images.values()])),
        reliableCorrespondences=int((tracks >= 3).sum()) if tracks is not None else 0,
    )
    runtime = sum(r.runtimeSeconds or 0 for name, r in ctx.stages.items() if name in {"camera-poses", "reconstruction"})
    peak = max([r.peakRssBytes or 0 for r in ctx.stages.values()] + [0])
    storage = sum(p.stat().st_size for p in ctx.workDir.rglob("*") if p.is_file())
    components = computeGiyProxy(ReconstructionState(), after, CostRecord(runtime, peak, storage, evaluated))
    ctx.path("metrics", "giy.json").write_text(json.dumps(components.asDict(), indent=1))
    return components.asDict()


def faceSemantics(ctx: JobContext, frameDir: Path, names: list[str]) -> dict:
    from yor.models.adapters.mediapipeFace import expressionChange
    from yor.models.registry import getAdapter

    adapter = getAdapter("mediapipe-face")
    landmarks, withFace, expressions = {}, [], {}
    reference = None
    for index, name in enumerate(names):
        image = cv2.cvtColor(cv2.imread(str(frameDir / name)), cv2.COLOR_BGR2RGB)
        observation = adapter.run(image)
        if observation is None:
            continue
        withFace.append(name)
        landmarks[name] = {"pixels": observation.landmarksPx.tolist(), "semanticDepth": observation.semanticDepth.tolist(), "blendshapes": observation.blendshapes}
        cv2.imwrite(str(ctx.path("masks", f"{Path(name).stem}_face.png")), observation.faceMask.astype(np.uint8) * 255)
        current = np.column_stack([observation.landmarksPx, observation.semanticDepth])
        if reference is None:
            reference = current
        expressions[name] = expressionChange(reference, current)
        ctx.progress("semantics", (index + 1) / len(names))
    ctx.path("landmarks", "face_landmarks.json").write_text(json.dumps({"landmarks": landmarks, "expressionChange": expressions, "note": "MediaPipe z is a relative semantic prior, not metric depth"}))
    ctx.addArtifact("landmarks", ctx.workDir / "landmarks" / "face_landmarks.json", "semantics")
    return {"withFace": withFace, "framesWithoutFace": len(names) - len(withFace)}


# Triangulates the chin landmark across views and cuts a flat base below it, perpendicular to the mean camera up vector
def faceBust(ctx: JobContext, sfmResult, mesh: GeometryBundle) -> dict:
    from yor.fiducials.scale import triangulatePoint
    from yor.reconstruction.fabrication import bustWithFlatBase

    landmarks = json.loads((ctx.workDir / "landmarks" / "face_landmarks.json").read_text())["landmarks"]
    views = [(n, np.array(landmarks[n]["pixels"])) for n in landmarks if n in sfmResult.images]
    if len(views) < 2:
        return {"bust": False, "reason": "chin landmark seen in fewer than two registered views"}
    scale = (ctx.completedOutputs("fiducials") or {}).get("scale") or 1.0
    chin = triangulatePoint([v[152] for _, v in views], [sfmResult.images[n].intrinsics for n, _ in views], [sfmResult.images[n].pose for n, _ in views]) * scale
    forehead = triangulatePoint([v[10] for _, v in views], [sfmResult.images[n].intrinsics for n, _ in views], [sfmResult.images[n].pose for n, _ in views]) * scale
    up = forehead - chin
    faceHeight = np.linalg.norm(up)
    up /= faceHeight
    origin = chin - 0.35 * faceHeight * up
    bust = bustWithFlatBase(mesh, origin, up, baseThickness=0.08 * faceHeight)
    bust.save(ctx.path("meshes", "dense_raw.npz"))
    return {"bust": True, "faceHeight": float(faceHeight), "units": mesh.units}


def runMultiImage(ctx: JobContext, inputs: list[Path], faceMode: bool = False) -> dict:
    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if len(validated["images"]) < 2:
        raise StageError("validation", "multi-image reconstruction needs at least two images", "use single-view or scene mode for one image")
    prepared = ctx.runStage("preprocessing", lambda: {"frames": prepareImages(ctx, validated["images"], ctx.config["sfm"].get("maxImageSize"))})
    return multiViewCore(ctx, prepared["frames"], ordered=False, faceMode=faceMode)


def runVideo(ctx: JobContext, inputs: list[Path], faceMode: bool = False) -> dict:
    from yor.reconstruction.video import SamplingConfig, extractFrames

    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if not validated["videos"]:
        raise StageError("validation", "video mode needs a video file")

    def extract() -> dict:
        frames = []
        videoConfig = ctx.config["video"]
        for videoIndex, name in enumerate(validated["videos"]):
            sampling = SamplingConfig(strategy=videoConfig.get("strategy", "interval"), intervalMs=videoConfig.get("intervalMs", 50.0), maxLongSide=ctx.config["sfm"].get("maxImageSize"))
            outputDir = ctx.path("observations", "extracted", ".keep").parent
            result = extractFrames(ctx.workDir / "observations" / "original" / name, ctx.path("frames", f"video{videoIndex}", ".keep").parent, sampling, lambda done, total: ctx.progress("frame-extraction", done / max(total, 1), f"decoded {done}/{total} frames"), lambda: ctx.shouldCancelFn() if ctx.shouldCancelFn else False)
            for frame in result.frames:
                target = outputDir / f"v{videoIndex}_{frame.path}"
                (ctx.workDir / "frames" / f"video{videoIndex}" / frame.path).replace(target)
                frames.append(target.name)
            (ctx.workDir / "frames" / f"video{videoIndex}" / "extraction.json").replace(ctx.path("observations", f"extraction_video{videoIndex}.json"))
            ctx.addArtifact("extraction-manifest", ctx.workDir / "observations" / f"extraction_video{videoIndex}.json", "frame-extraction")
        return {"frames": frames, "count": len(frames)}

    extracted = ctx.runStage("frame-extraction", extract)
    return multiViewCore(ctx, extracted["frames"], ordered=True, faceMode=faceMode)


def runDynamic(ctx: JobContext, inputs: list[Path]) -> dict:
    from yor.reconstruction.dynamic import DynamicConfig, reconstructDynamic
    from yor.reconstruction.video import SamplingConfig, extractFrames

    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if not validated["videos"]:
        raise StageError("validation", "dynamic mode needs a video")
    dynamicConfig = ctx.config.get("dynamic", {})

    def extract() -> dict:
        sampling = SamplingConfig(intervalMs=dynamicConfig.get("intervalMs", 200.0), maxLongSide=dynamicConfig.get("maxLongSide", 640))
        result = extractFrames(ctx.workDir / "observations" / "original" / validated["videos"][0], ctx.path("observations", "extracted", ".keep").parent, sampling)
        return {"frames": [f.path for f in result.frames], "timestamps": [f.timestampMs for f in result.frames]}

    extracted = ctx.runStage("frame-extraction", extract)

    def reconstruct() -> dict:
        config = DynamicConfig(**{k: v for k, v in dynamicConfig.items() if k in DynamicConfig.__dataclass_fields__})
        return reconstructDynamic(ctx.workDir / "observations" / "extracted", extracted["frames"], extracted["timestamps"], ctx.path("dynamic", ".keep").parent, config, lambda a, b: ctx.progress("reconstruction", a / b, f"frame {a}/{b}"))

    summary = ctx.runStage("reconstruction", reconstruct)
    for path in sorted((ctx.workDir / "dynamic").glob("*.ply")) + sorted((ctx.workDir / "dynamic").glob("*.json")) + sorted((ctx.workDir / "dynamic").glob("*.npz")):
        ctx.addArtifact("geometry-sequence" if "sequence" in path.name else "pointcloud", path, "reconstruction")
    return summary


def runPipeline(mode: str, inputs: list[Path], ctx: JobContext) -> dict:
    started = time.time()
    runners = {
        "single-view": runSingleView, "scene": runScene, "multi-image": runMultiImage, "video": runVideo,
        "face": lambda c, i: (runVideo(c, i, True) if any(Path(p).suffix.lower() in {".mp4", ".mov", ".m4v", ".webm"} for p in i) else runMultiImage(c, i, True)),
        "dynamic": runDynamic,
    }
    if mode not in runners:
        raise StageError("validation", f"mode {mode} is not runnable as a single job (progressive refinement uses the project API)")
    result = runners[mode](ctx, inputs)
    summary = {"mode": mode, "jobId": ctx.jobId, "config": ctx.config, "result": result, "stages": ctx.stageSummary(), "wallSeconds": time.time() - started}
    ctx.path("metrics", "job_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    ctx.addArtifact("job-summary", ctx.workDir / "metrics" / "job_summary.json", "export")
    return summary
