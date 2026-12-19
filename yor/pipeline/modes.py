from __future__ import annotations

import gc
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
from yor.reconstruction.pointmap import concatenateMeshes, gridMeshFromPointMap, occludedBackgroundLayer


def exportStage(ctx: JobContext, mesh: GeometryBundle, name: str, formats: list[str], stage: str = "export") -> list[str]:
    texture = bakeProjectedTexture(ctx, mesh) if mesh.metadata.get("textureProjection") and {"glb", "gltf"} & set(formats) else None
    paths = exportMesh(mesh, ctx.path("meshes", name), formats, texture)
    labelsPath = ctx.workDir / "meshes" / "coarse_components.npy"
    if texture is not None and labelsPath.exists():
        from yor.reconstruction.components import componentNames, transferComponents
        from yor.reconstruction.export import exportComponents

        coarse = GeometryBundle.load(ctx.workDir / mesh.metadata["textureProjection"]["coarseMesh"])
        labels = transferComponents(np.load(labelsPath), coarse.positions, surfacePositions(mesh))
        paths += exportComponents(mesh, labels, componentNames, ctx.path("meshes", name), texture)
    for path in paths:
        ctx.addArtifact("mesh" if path.suffix != ".json" else "mesh-summary", path, stage, variant=name, format=path.suffix[1:])
    return [str(p) for p in paths]


# UV texture from the input photo, baked once on the coarse model surface and carried onto every exported variant
def bakeProjectedTexture(ctx: JobContext, mesh: GeometryBundle):
    from yor.reconstruction.texture import BakedTexture, BakeSettings, FrameSplit, PhotoCamera, diffusePhotoColours, prepareTexels, shadeTexels, transferAtlas

    projection = mesh.metadata["textureProjection"]
    if mesh.get("colors") is None:
        return None
    started = time.perf_counter()
    scale = float(projection["scale"])
    coarsePath = ctx.workDir / projection.get("coarseMesh", "missing")
    coarse = GeometryBundle.load(coarsePath) if coarsePath.exists() else GeometryBundle(mesh.positions / scale, mesh.faces, attributes={k: v for k, v in mesh.attributes.items()})
    cachePath = ctx.workDir / "meshes" / "texture_atlas.npz"
    vertexGroups = None
    if cachePath.exists():
        cached = np.load(cachePath)
        baked = BakedTexture(cached["vertexMap"], cached["faces"], cached["uvs"], cached["image"], float(cached["photoFraction"]), cached["toneGain"].tolist(), cached["toneOffset"].tolist(), cached["normalImage"] if "normalImage" in cached.files else None)
        info = json.loads(str(cached["info"]))
    else:
        image = cv2.cvtColor(cv2.imread(str(ctx.workDir / projection["image"])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(ctx.workDir / projection["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        camera = PhotoCamera(image, mask, np.asarray(projection["cameraPosition"], float), np.asarray(projection["cameraUp"], float), float(projection["fovyDegrees"]))
        textureConfig = ctx.config.get("texture", {})
        texels = prepareTexels(coarse.positions, coarse.faces, int(textureConfig.get("size", 2048)))
        info = {"atlasSeconds": round(time.perf_counter() - started, 2)}
        parsing = coarse.metadata.get("faceParsing", {})
        classes, frames = None, None
        if parsing.get("applied"):
            classes = cv2.imread(str(ctx.workDir / parsing["classesImage"]), cv2.IMREAD_GRAYSCALE).astype(np.int16) - 1
            if coarse.get("glassesFrame") is not None:
                readRgb = lambda name: cv2.cvtColor(cv2.imread(str(ctx.workDir / name)), cv2.COLOR_BGR2RGB)
                frameMaskPath = ctx.workDir / "masks" / "glasses_frame.png"
                frameMask = cv2.imread(str(frameMaskPath), cv2.IMREAD_GRAYSCALE) > 127 if frameMaskPath.exists() else None
                frames = FrameSplit(readRgb(parsing["glasses"]["removedImage"]), readRgb(parsing["glasses"]["frameColourImage"]), coarse.get("glassesFrame").astype(bool), frameMask)
        colours = coarse.get("colors")
        critic = textureConfig.get("critic", {})
        settings = None
        if critic.get("enabled") and classes is not None and textureConfig.get("unseenFill") == "harmonic":
            # Generator against critic on a smaller atlas; the winning settings then bake the full-size texture below
            from yor.reconstruction.adversarial import adversarialBake

            searchTexels = prepareTexels(coarse.positions, coarse.faces, int(critic.get("searchSize", 1024)))
            report = lambda done, total, score, best: ctx.progress("export", done / total, f"texture critic round {done}/{total}: score {score:.3f} (best {best:.3f})")
            *_, search = adversarialBake(searchTexels, coarse.positions, coarse.faces, coarse.get("provenance"), coarse.get("colors"), camera, frames, classes,
                                         threshold=float(critic.get("threshold", 0.75)), maxRounds=int(critic.get("maxRounds", 8)), criticSide=int(critic.get("side", 512)), progress=report)
            settings = BakeSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in search["settings"].items()})
            ctx.path("metrics", "critic.json").write_text(json.dumps(search, indent=1, default=float))
            info["critic"] = {k: search[k] for k in ("threshold", "passed", "score", "rounds", "seconds", "settings")}
        if textureConfig.get("unseenFill") == "harmonic":
            colours, info["unseenFill"] = diffusePhotoColours(coarse.positions, coarse.faces, coarse.get("provenance"), camera, frames, classes, coarse.get("colors"), settings=settings)
            vertexGroups = info["unseenFill"].pop("vertexGroups", None)
            if vertexGroups is not None:
                np.save(ctx.path("meshes", "coarse_groups.npy"), vertexGroups)
        info["glassesFrames"] = frames is not None
        facing = (settings.facingLow, settings.facingHigh) if settings is not None else tuple(textureConfig.get("photoFacing", (0.1, 0.45)))
        detailGroups = vertexGroups if textureConfig.get("unseenDetail", True) else None
        detailInfo: dict = {}
        baked = shadeTexels(texels, colours, coarse.get("provenance"), camera, facing=facing, frames=frames, vertexGroups=detailGroups, classes=classes, detailInfo=detailInfo, settings=settings)
        if detailInfo:
            info["unseenDetail"] = detailInfo
        synthesis = textureConfig.get("synthesis", {})
        if synthesis.get("enabled"):
            from yor.reconstruction.synthesis import synthesizeViews

            toned = np.clip(coarse.get("colors") * np.array(baked.toneGain) + np.array(baked.toneOffset), 0, 255)
            views, info["synthesis"] = synthesizeViews(coarse.positions, coarse.faces, toned, camera, synthesis, ctx.config.get("seed", 0))
            baked = shadeTexels(texels, colours, coarse.get("provenance"), camera, views, facing=facing, frames=frames)
        info["bakeSeconds"] = round(time.perf_counter() - started, 2)
        extra = {"normalImage": baked.normalImage} if baked.normalImage is not None else {}
        np.savez_compressed(cachePath, vertexMap=baked.vertexMap, faces=baked.faces, uvs=baked.uvs, image=baked.image, photoFraction=baked.photoFraction, toneGain=baked.toneGain, toneOffset=baked.toneOffset, info=json.dumps(info), **extra)
    unscaled = mesh.positions / scale
    if vertexGroups is not None and not (ctx.workDir / "meshes" / "coarse_components.npy").exists():
        from yor.reconstruction.components import vertexComponents

        frameVertices = coarse.get("glassesFrame")
        np.save(ctx.path("meshes", "coarse_components.npy"), vertexComponents(coarse.positions, coarse.faces, coarse.get("provenance"), camera, classes, vertexGroups, frameVertices))
    sameSurface = len(unscaled) == len(coarse.positions) and len(mesh.faces) == len(coarse.faces) and np.array_equal(mesh.faces, coarse.faces)
    if not sameSurface:
        transferStarted = time.perf_counter()
        baked = transferAtlas(baked, coarse.positions, coarse.faces, unscaled, mesh.faces, surfacePositions(mesh))
        info = {**info, "transferSeconds": round(time.perf_counter() - transferStarted, 2)}
    mesh.metadata["texture"] = {
        "size": int(baked.image.shape[0]), "photoTexelFraction": round(baked.photoFraction, 4), "seconds": round(time.perf_counter() - started, 2), **info,
        "source": "input photo projected onto camera-facing surface; elsewhere " + ("adversarially synthesised views of the model colours (generative)" if "synthesis" in info else "photo colours interpolated across the unseen surface" + (" within face-parsing classes" if info.get("unseenFill", {}).get("semantic") else "") + " (interpolated, not observed)" if info.get("unseenFill", {}).get("applied") else "TripoSR colour field, tone-matched (generative)") + ("; eyeglasses frame coloured from the photo's frame pixels" if info.get("glassesFrames") else "") + ("; unseen hair, skin and clothing carry the photo's own fine detail of that class, tiled (generative)" if info.get("unseenDetail") else "") + (f"; bake settings searched against an adversarial patch critic (score {info['critic']['score']:.3f}, threshold {info['critic']['threshold']})" if "critic" in info else ""),
        "toneGain": [round(v, 4) for v in baked.toneGain], "toneOffset": [round(v, 3) for v in baked.toneOffset],
    }
    return baked


# Where a variant's vertices sit on the coarse surface the texture was baked on: unscaled, and relief displacement undone
def surfacePositions(mesh: GeometryBundle) -> np.ndarray:
    projection = mesh.metadata["textureProjection"]
    unscaled = mesh.positions / float(projection["scale"])
    ratio = mesh.get("reliefRatio")
    origin = np.asarray(projection["cameraPosition"], float)
    return origin + (unscaled - origin) / ratio[:, None] if ratio is not None else unscaled


# preserveDetail skips decimation and smoothing, which would undo a detail stage that already ran
def finishMesh(ctx: JobContext, mesh: GeometryBundle, baseName: str, preserveDetail: bool = False) -> dict:
    from yor.fusion.completion import measuredOnlyMesh
    from yor.reconstruction.fabrication import cleanMesh, decimate, makeWatertight, printabilityReport, smooth

    meshConfig = ctx.config["mesh"]
    outputs: dict = {}

    def optimize() -> dict:
        cleaned, stats = cleanMesh(mesh)
        if meshConfig.get("targetFaces") and not preserveDetail:
            cleaned = decimate(cleaned, meshConfig["targetFaces"])
        if meshConfig.get("smoothIterations") and not preserveDetail:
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
    validated = ctx.runStage("validation", lambda: validateAndPreserve(ctx, inputs))
    if len(validated["images"]) != 1:
        raise StageError("validation", f"single-view mode needs exactly one image, got {len(validated['images'])}", "use multi-image mode for several photos")
    imagePath = ctx.workDir / "observations" / "original" / validated["images"][0]
    inferred = ctx.runStage("reconstruction", lambda: singleViewReconstruction(ctx, imagePath))
    detail = ctx.runStage("detail-transfer", lambda: singleViewDetail(ctx, imagePath))
    mesh = GeometryBundle.load(ctx.workDir / "meshes" / "raw.npz")
    return {"inference": inferred, "detail": detail, **finishMesh(ctx, mesh, "object", preserveDetail=True)}


def singleViewReconstruction(ctx: JobContext, imagePath: Path) -> dict:
    from PIL import Image

    from yor.models.adapters.triposr import TripoSrInput
    from yor.models.registry import getAdapter

    ctx.progress("reconstruction", None, "running TripoSR (no reliable percentage available)")
    adapter = getAdapter("triposr")
    single = ctx.config.get("singleView", {})
    bundle, info = adapter.run(TripoSrInput(Image.open(imagePath), resolution=ctx.config["triposr"]["resolution"], foregroundRatio=single.get("foregroundRatio", 0.85)))
    info["prepared"].save(ctx.path("masks", "prepared_input.png"))
    cv2.imwrite(str(ctx.path("masks", "foreground.png")), info["mask"].astype(np.uint8) * 255)
    bundle.metadata.pop("preparedImage", None)
    bundle.save(ctx.path("meshes", "triposr_raw.npz"))
    ctx.addArtifact("mask", ctx.workDir / "masks" / "foreground.png", "reconstruction")
    result = {"timings": {k: v for k, v in info.items() if k.endswith("Seconds")}, "geometry": bundle.summary(), "preparedFrame": info["frame"]}
    if single.get("shapePrior"):
        from yor.models.registry import availability, modelSpecs

        status = availability(modelSpecs[single["shapePrior"]])
        if status["available"] or single.get("shapePriorRequired"):
            result["shapePrior"] = singleViewShapePrior(ctx, bundle, info["prepared"], info["mask"], single)
        else:
            # Optional in a profile: say so in the stage result and keep TripoSR's shape
            result["shapePrior"] = {"applied": False, "model": single["shapePrior"], "reason": "; ".join(status["blockedReasons"])}
            ctx.progress("reconstruction", None, f"{single['shapePrior']} unavailable ({result['shapePrior']['reason']}); using TripoSR's shape")
    return result


# A stronger 360-degree generator replaces TripoSR's shape; TripoSR still fixes the camera frame the prior is registered into
def singleViewShapePrior(ctx: JobContext, reference: GeometryBundle, prepared, mask: np.ndarray, single: dict) -> dict:
    from PIL import Image

    from yor.models.adapters.triposg import triposgInput
    from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
    from yor.models.registry import availability, loadAdapter, modelSpecs
    from yor.reconstruction.shapePrior import alignShapePrior, applyTransform, cameraVisible, refineToSilhouette
    from yor.reconstruction.texture import PhotoCamera

    modelId = single["shapePrior"]
    status = availability(modelSpecs[modelId])
    if not status["available"]:
        raise StageError("reconstruction", f"shape prior {modelId} is blocked: {'; '.join(status['blockedReasons'])}", "install it with scripts/install_models.py or remove singleView.shapePrior")
    steps = int(single.get("shapePriorSteps", 50))
    timings: dict = {}
    started = time.perf_counter()
    detected = detectPhotoFace(ctx, prepared, single)
    timings["faceParsingSeconds"] = time.perf_counter() - started
    # Generators turn eyeglasses into thick shells fused to the face; with the frame painted out the head comes back bare and
    # the frame is rebuilt from the photo's own outline as a separate part
    separate = bool(detected.get("separateGlasses"))
    conditioning = Image.fromarray(detected["removed"]) if separate else prepared
    suffix = "_noglasses" if separate else ""
    latentPath = ctx.path("meshes", f"{modelId}_latents{suffix}.npy")
    rawPath = ctx.path("meshes", f"{modelId}_raw{suffix}.npz")
    # Sampling and decoding are the slow parts, so a rerun reuses what an interrupted job already wrote
    prior = GeometryBundle.load(rawPath) if rawPath.exists() and latentPath.exists() and latentPath.stat().st_mtime <= rawPath.stat().st_mtime else None
    decoded = prior.metadata.get("decode") if prior is not None else None
    if decoded is None:
        # Not the process-wide cache: 8 GB of float32 weights should not stay resident in the worker between jobs
        adapter = loadAdapter(modelId)
        adapter.load()
        seed, retries = int(single.get("shapePriorSeed", 0)), int(single.get("shapePriorRetries", 0))
        attempts = []
        # A resumed job skips seeds an earlier attempt already found degenerate
        while not latentPath.exists() and ctx.path("meshes", f"{modelId}_latents{suffix}_failed_seed{seed}.npy").exists():
            attempts.append({"seed": seed, "healthy": False, "note": "found degenerate by an earlier attempt"})
            seed += 1
        latents = np.load(latentPath) if latentPath.exists() else None
        while True:
            if latents is None:
                started = time.perf_counter()
                ctx.progress("reconstruction", 0.0, f"running {modelId} ({steps} flow steps; minutes per step on CPU), seed {seed}")
                latents = adapter.generateLatents(triposgInput(conditioning, mask), steps=steps, seed=seed, progress=lambda done, total: ctx.progress("reconstruction", done / total, f"{modelId} step {done}/{total}"))
                np.save(latentPath, latents)
                timings["samplingSeconds"] = timings.get("samplingSeconds", 0.0) + time.perf_counter() - started
            health = adapter.fieldHealth(latents)
            healthy = health["largestShare"] >= 0.9 and health["insideFraction"] >= 0.03
            attempts.append({"seed": seed, "healthy": healthy, **health})
            if healthy or len(attempts) > retries:
                break
            # A failed sample is kept beside the job, never overwritten, and sampling restarts from another seed
            latentPath.rename(ctx.path("meshes", f"{modelId}_latents{suffix}_failed_seed{seed}.npy"))
            ctx.progress("reconstruction", None, f"{modelId} sample with seed {seed} is degenerate ({health['components']} pieces, {health['insideFraction']:.3f} solid); resampling")
            seed, latents = seed + 1, None
        ctx.progress("reconstruction", None, f"decoding the {modelId} surface")
        prior, decoded = adapter.decode(latents, octreeDepth=int(single.get("shapePriorOctreeDepth", 8)))
        decoded["samples"] = attempts
        prior.metadata["decode"] = decoded
        prior.save(rawPath)
        # Torch modules sit in reference cycles; collect now or 8 GB stays resident through the rest of the job
        del adapter
        gc.collect()
    timings.update({k: v for k, v in decoded.items() if k.endswith("Seconds")})
    samples = decoded.get("samples") or []
    if samples and not samples[-1]["healthy"]:
        # Every sample was a fragmented shell: registering one would only dress a broken surface in the photo's outline
        reason = f"every {modelId} sample was degenerate (seeds {', '.join(str(sample['seed']) for sample in samples)}); kept TripoSR's shape"
        ctx.progress("reconstruction", None, f"{modelId} prior rejected: {reason}")
        return {"applied": False, "model": modelId, "reason": reason, "timings": timings, "samples": samples}

    started = time.perf_counter()
    up = np.array([0.0, 0.0, 1.0])
    coarseCamera = PhotoCamera(np.zeros((256, 256, 3), np.uint8), np.ones((256, 256), bool), inputCameraPosition, up, inputFovyDegrees)
    transform, registration = alignShapePrior(prior, reference, coarseCamera, mask)
    positions = applyTransform(prior.positions, transform)
    positions, silhouetteFit = refineToSilhouette(positions, prior.faces, coarseCamera, mask)
    positions, head = singleViewHeadFit(positions, prior.faces, prepared)
    timings["alignSeconds"] = time.perf_counter() - started
    started = time.perf_counter()
    positions, frameVertices, glassesMesh, parsing = singleViewFaceParsing(ctx, positions, prior.faces, detected)
    timings["faceParsingSeconds"] += time.perf_counter() - started
    headFaces = prior.faces

    aligned = GeometryBundle(positions, prior.faces, units=Units.ARBITRARY, coordinateFrame="triposr-object", modelRegistry=list(prior.modelRegistry) + list(reference.modelRegistry), metadata=dict(reference.metadata))
    side = 1024
    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), inputCameraPosition, up, inputFovyDegrees)
    _, _, _, firstHit = camera.cast(positions, prior.faces, side)
    visible = cameraVisible(positions, camera, firstHit, 0.004 * float(np.linalg.norm(np.ptp(positions, axis=0))))
    provenance = np.where(visible, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.GENERATIVE)).astype(np.uint8)
    if glassesMesh is not None:
        # Visibility is the bare head's, so skin behind the thin rims still takes the photo (with its frame painted out)
        glassesPositions, glassesFaces, part = glassesMesh
        positions = np.concatenate([positions, glassesPositions])
        aligned = GeometryBundle(positions, np.concatenate([headFaces, glassesFaces + len(prior.positions)]), units=Units.ARBITRARY, coordinateFrame="triposr-object", modelRegistry=aligned.modelRegistry, metadata=aligned.metadata)
        # The front's outline is the photo's and its depth estimated; the temples are placed by rule beyond what the photo shows
        provenance = np.concatenate([provenance, np.where(part == 0, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.EXTRAPOLATED)).astype(np.uint8)])
        visible = np.concatenate([visible, part == 0])
        frameVertices = np.concatenate([np.zeros(len(prior.positions), bool), np.ones(len(glassesPositions), bool)])
    # The prior is generated everywhere; where the photo sees it, the detail stage moves it onto monocular depth
    aligned.setAttribute("provenance", provenance)
    # Base colours where the photo saw nothing: TripoSR's colour field at the nearest point of its surface (generative)
    from scipy.spatial import cKDTree

    aligned.setAttribute("colors", reference.get("colors")[cKDTree(reference.positions).query(positions)[1]])
    aligned.setAttribute("uncertainty", np.where(visible, 0.3, 1.0))
    aligned.setAttribute("confidence", np.where(visible, 0.5, 0.15))
    if frameVertices is not None:
        aligned.setAttribute("glassesFrame", frameVertices.astype(np.uint8))
    aligned.metadata.update({"shapePrior": {"model": modelId, "steps": steps, "registration": registration, "silhouette": silhouetteFit, "head": head}, "visibleFraction": float(visible.mean()), "faceParsing": parsing})
    minIou = float(single.get("shapePriorMinIou", 0.8))
    if silhouetteFit["iouAfter"] < minIou:
        # A prior that cannot be made to cover the photo's outline is broken or a different object: keep TripoSR's shape
        aligned.save(ctx.path("meshes", "prior_rejected.npz"))
        reason = f"silhouette IoU {silhouetteFit['iouAfter']:.3f} after registration is below {minIou}; kept TripoSR's shape"
        ctx.progress("reconstruction", None, f"{modelId} prior rejected: {reason}")
        return {"applied": False, "model": modelId, "reason": reason, "timings": timings, "registration": registration, "silhouette": silhouetteFit, "head": head}
    aligned.save(ctx.path("meshes", "prior_aligned.npz"))
    return {"applied": True, "model": modelId, "timings": timings, "decoderQueries": decoded["decoderQueries"], "gridResolution": decoded["gridResolution"], "registration": registration, "silhouette": silhouetteFit, "head": head, "faceParsing": parsing, "vertices": aligned.count, "faces": int(len(aligned.faces))}


# Face landmarks (local MediaPipe, no identity) on the photo and on a clay render of the prior re-pose the prior's head
def singleViewHeadFit(positions: np.ndarray, faces: np.ndarray, prepared, side: int = 1024) -> tuple[np.ndarray, dict]:
    from PIL import Image

    from yor.models.adapters.mediapipeFace import faceOvalIds, rigidLandmarkIds
    from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
    from yor.models.registry import availability, getAdapter, modelSpecs
    from yor.reconstruction.shapePrior import articulateHead, clayRender
    from yor.reconstruction.texture import PhotoCamera

    if not availability(modelSpecs["mediapipe-face"])["available"]:
        return positions, {"applied": False, "reason": "mediapipe-face not installed"}
    landmarker = getAdapter("mediapipe-face")
    photoFace = landmarker.run(np.ascontiguousarray(np.asarray(prepared.convert("RGB").resize((side, side), Image.LANCZOS))))
    if photoFace is None:
        return positions, {"applied": False, "reason": "no face in the photo"}
    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), inputCameraPosition, np.array([0.0, 0.0, 1.0]), inputFovyDegrees)
    rounds = []
    for _ in range(2):
        render, distance = clayRender(positions, faces, camera, side)
        renderFace = landmarker.run(render)
        if renderFace is None:
            return positions, {"applied": bool(rounds), "reason": "no face found on the prior's render", "rounds": rounds}
        positions, info = articulateHead(positions, camera, distance, renderFace.landmarksPx, photoFace.landmarksPx, sorted(set(rigidLandmarkIds + faceOvalIds)))
        rounds.append(info)
    return positions, {"applied": True, "rounds": rounds}


# Local face parsing (no identity, nothing leaves the machine) on the photo before the generator runs: hair/skin/clothing
# classes for the unseen colour fill, and the photo's eyeglasses frame, painted out of the generator's input when found
def detectPhotoFace(ctx: JobContext, prepared, single: dict) -> dict:
    from yor.models.registry import availability, getAdapter, modelSpecs
    from yor.reconstruction.glasses import photoGlasses, ruleGlasses, splitFrameImages

    if not single.get("faceParsing"):
        return {"info": {"applied": False, "reason": "disabled"}}
    status = availability(modelSpecs["mediapipe-face"])
    if not status["available"]:
        return {"info": {"applied": False, "reason": f"mediapipe-face: {'; '.join(status['blockedReasons'])}"}}
    image = np.ascontiguousarray(np.asarray(prepared.convert("RGB")))
    face = getAdapter("mediapipe-face").run(image)
    if face is None:
        return {"info": {"applied": False, "reason": "no face in the photo"}}
    foreground = cv2.imread(str(ctx.workDir / "masks" / "foreground.png"), cv2.IMREAD_GRAYSCALE) > 127
    foreground = cv2.resize(foreground.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    # The parsing model is research-only; without it, landmark and skin-colour rules give the classes, and traced rims the frame
    parserStatus = availability(modelSpecs["face-parsing"])
    rules = ruleGlasses(image, face.landmarksPx, foreground)
    if parserStatus["available"]:
        parsed, model = photoGlasses(image, face.landmarksPx, getAdapter("face-parsing")), "face-parsing"
        if rules["found"]:
            parsed.update({k: rules[k] for k in ("frame", "frameFront", "rims", "frameShape", "rimConfidence", "framePixels")})
    else:
        parsed, model = rules, "rules (mediapipe-face landmarks and photo skin colour)"
    cv2.imwrite(str(ctx.path("masks", "face_classes.png")), (parsed["classes"].astype(np.int16) + 1).astype(np.uint8))
    summary = {k: v for k, v in parsed.items() if not isinstance(v, np.ndarray) and k not in ("classSource", "rims")}
    info = {"applied": True, "model": model, "classesImage": "masks/face_classes.png", "glasses": summary}
    if not parserStatus["available"]:
        info.update({"parserBlocked": "; ".join(parserStatus["blockedReasons"]), "classSource": parsed["classSource"]})
    detected = {"info": info, "image": image, "landmarks": face.landmarksPx, "parsed": parsed}
    if not parsed["found"]:
        return detected
    removed, frameColour = splitFrameImages(image, parsed["frame"])
    cv2.imwrite(str(ctx.path("masks", "glasses_frame.png")), parsed["frame"].astype(np.uint8) * 255)
    cv2.imwrite(str(ctx.path("masks", "glasses_removed.png")), cv2.cvtColor(removed, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(ctx.path("masks", "glasses_frame_colour.png")), cv2.cvtColor(frameColour, cv2.COLOR_RGB2BGR))
    info["glasses"].update({"removedImage": "masks/glasses_removed.png", "frameColourImage": "masks/glasses_frame_colour.png"})
    detected.update({"removed": removed, "separateGlasses": bool(single.get("separateGlasses", True)) and "frameShape" in parsed})
    return detected


# After registration: either a 3D frame built from the photo's outline (head generated without glasses), or the prior's own
# frame matched to the photo's so each takes the other's colour only where they coincide
def singleViewFaceParsing(ctx: JobContext, positions: np.ndarray, faces: np.ndarray, detected: dict) -> tuple[np.ndarray, np.ndarray | None, tuple | None, dict]:
    from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
    from yor.reconstruction.glasses import buildFrameMesh, flattenGhostFrame, ghostFrameVertices, priorFrameVertices
    from yor.reconstruction.texture import PhotoCamera

    info = detected["info"]
    if not info.get("applied") or not detected["parsed"]["found"]:
        return positions, None, None, info
    image, parsed = detected["image"], detected["parsed"]
    camera = PhotoCamera(image, np.ones(image.shape[:2], bool), inputCameraPosition, np.array([0.0, 0.0, 1.0]), inputFovyDegrees)
    if detected.get("separateGlasses"):
        # A generator given the painted-out photo can still leave a thin ghost of the frame; it is laid flat on the face first
        landmarks = detected["landmarks"]
        focal = (image.shape[0] / 2) / np.tan(np.radians(inputFovyDegrees) / 2)
        faceWidth = float(np.linalg.norm(landmarks[234] - landmarks[454])) * float(np.linalg.norm(inputCameraPosition)) / focal
        ghost = ghostFrameVertices(positions, faces, camera, parsed["frameFront"], faceWidth)
        if ghost.any():
            positions = flattenGhostFrame(positions, faces, ghost, rings=1)
        info["glasses"]["ghostVerticesFlattened"] = int(ghost.sum())
        # The front (rims and bridge) is extruded from the photo; the temples are tubes, so their pixels stay out of the extrusion
        glassesPositions, glassesFaces, part, frameInfo = buildFrameMesh(positions, faces, camera, parsed["frameFront"], landmarks, parsed["frameShape"])
        info["glasses"]["built"] = frameInfo
        return positions, None, ((glassesPositions, glassesFaces, part) if frameInfo["applied"] else None), info
    frameVertices, frameInfo = priorFrameVertices(positions, faces, camera, parsed["glasses"] > 0.5, parsed["frame"])
    info["glasses"]["prior"] = frameInfo
    return positions, (frameVertices if frameInfo["applied"] else None), None, info


# Custom detail stage: Taubin-clean the marching-cubes surface, subdivide, and move what the photo saw to the photo's monocular relief
def singleViewDetail(ctx: JobContext, imagePath: Path) -> dict:
    from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
    from yor.models.registry import availability, getAdapter, modelSpecs
    from yor.reconstruction.fabrication import smooth
    from yor.reconstruction.relief import displaceAlongRays, reliefField, resampleToPrepared, smoothUnseen, subdivideMidpoint
    from yor.reconstruction.texture import PhotoCamera

    single = ctx.config.get("singleView", {})
    timings: dict = {}
    started = time.perf_counter()
    priorPath = ctx.workDir / "meshes" / "prior_aligned.npz"
    usePrior = bool(single.get("shapePrior")) and priorPath.exists()
    # A dense, clean prior needs no smoothing or subdivision, and only fine relief: its own low frequencies are better
    if usePrior:
        single = {**single, **single.get("priorDetail", {})}
    bundle = GeometryBundle.load(priorPath if usePrior else ctx.workDir / "meshes" / "triposr_raw.npz")
    frame = bundle.metadata["preparedFrame"]
    if single.get("coarseSmoothing"):
        bundle = smooth(bundle, single["coarseSmoothing"])
    bundle.save(ctx.path("meshes", "coarse.npz"))
    timings["coarseSeconds"] = time.perf_counter() - started

    image = cv2.cvtColor(cv2.imread(str(imagePath)), cv2.COLOR_BGR2RGB)
    depthModel = single.get("depthModel", "moge2-vits")
    scene = None
    if availability(modelSpecs[depthModel])["available"]:
        started = time.perf_counter()
        ctx.progress("detail-transfer", None, f"running {depthModel} on the original photo")
        scene = getAdapter(depthModel).run(image, resolutionLevel=ctx.config["moge"]["resolutionLevel"], maxSide=single.get("depthMaxSide", ctx.config["moge"]["maxSide"]))
        timings["depthSeconds"] = time.perf_counter() - started
    foreground = cv2.imread(str(ctx.workDir / "masks" / "foreground.png"), cv2.IMREAD_GRAYSCALE) > 127

    relief: dict = {"applied": False, "reason": f"{depthModel} not installed" if scene is None else "disabled"}
    coarse = bundle
    for _ in range(int(single.get("subdivisions", 0))):
        bundle = subdivideMidpoint(bundle)
    bundle.setAttribute("reliefRatio", np.ones(len(bundle.positions)))
    if scene is not None and single.get("reliefStrength", 0) > 0:
        started = time.perf_counter()
        side = int(single.get("reliefResolution", 1024))
        camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), inputCameraPosition, np.array([0.0, 0.0, 1.0]), inputFovyDegrees)
        _, _, _, modelDistance = camera.cast(coarse.positions, coarse.faces, side)
        distanceMap = np.full(scene.mask.shape, np.nan)
        distanceMap[scene.mask] = np.linalg.norm(scene.points.positions, axis=1)
        photoDistance = resampleToPrepared(distanceMap, (image.shape[1], image.shape[0]), frame, side)
        mask = cv2.resize(foreground.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
        change, weight, relief = reliefField(modelDistance, photoDistance, mask, float(single.get("reliefBand", 0.08)))
        if relief["applied"]:
            diagonal = float(np.linalg.norm(np.ptp(coarse.positions, axis=0)))
            bundle.positions, ratio = displaceAlongRays(bundle.positions, bundle.faces, camera, change, weight, modelDistance, float(single["reliefStrength"]), 0.03 * diagonal)
            bundle.setAttribute("reliefRatio", ratio)
            relief.update({"strength": single["reliefStrength"], "displacedVertices": int((np.abs(ratio - 1) > 1e-6).sum()), "meanAbsChange": float(np.abs(np.linalg.norm(bundle.positions - inputCameraPosition, axis=1) * (1 - 1 / ratio)).mean())})
            np.savez_compressed(ctx.path("meshes", "relief_field.npz"), change=change, weight=weight, modelDistance=modelDistance, photoDistance=photoDistance)
        timings["reliefSeconds"] = time.perf_counter() - started
    if single.get("unseenSmoothing"):
        started = time.perf_counter()
        bundle = smoothUnseen(bundle, int(single["unseenSmoothing"]))
        timings["unseenSmoothSeconds"] = time.perf_counter() - started
    bundle.metadata["detailTransfer"] = {"model": depthModel, "subdivisions": int(single.get("subdivisions", 0)), "unseenSmoothing": int(single.get("unseenSmoothing", 0)), **relief}

    unscaledHeight = float(np.ptp(bundle.positions[:, 2]))
    scaleNote = estimateObjectScale(bundle, scene, foreground, frame, (image.shape[1], image.shape[0])) if scene is not None else "unknown: no monocular depth model"
    bundle.metadata["textureProjection"] = {
        "image": "masks/prepared_input.png", "mask": "masks/foreground.png", "coarseMesh": "meshes/coarse.npz", "cameraPosition": inputCameraPosition.tolist(), "cameraUp": [0.0, 0.0, 1.0],
        "fovyDegrees": inputFovyDegrees, "scale": float(np.ptp(bundle.positions[:, 2])) / unscaledHeight if unscaledHeight > 0 else 1.0,
    }
    bundle.save(ctx.path("meshes", "raw.npz"))
    return {"timings": timings, "relief": relief, "scale": scaleNote, "faces": int(len(bundle.faces)), "vertices": int(len(bundle.positions))}


# Monocular depth constraint: MoGe's metric pointmap of the masked object sets an estimated physical size (never "calibrated")
def estimateObjectScale(bundle: GeometryBundle, scene, foreground: np.ndarray, frame: dict, originalSize: tuple[int, int]) -> str:
    # The foreground mask lives in TripoSR's recentred frame; map every depth pixel back into it
    height, width = scene.mask.shape
    columns = (np.arange(width) + 0.5) * originalSize[0] / width - frame["offsetX"]
    rows = (np.arange(height) + 0.5) * originalSize[1] / height - frame["offsetY"]
    inside = (columns[None, :] >= 0) & (columns[None, :] < foreground.shape[1]) & (rows[:, None] >= 0) & (rows[:, None] < foreground.shape[0])
    objectMask = np.zeros((height, width), bool)
    rowIndex = np.clip(rows.astype(int), 0, foreground.shape[0] - 1)
    columnIndex = np.clip(columns.astype(int), 0, foreground.shape[1] - 1)
    objectMask[inside] = foreground[np.ix_(rowIndex, columnIndex)][inside]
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
    bundle.positions = bundle.positions * float(visibleHeight / meshHeight)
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
        layer = occludedBackgroundLayer(scene.depth, scene.mask, image, scene.intrinsics, mesh)
        if layer is not None:
            concatenateMeshes(mesh, layer, {"completion": "background behind occluders is INTERPOLATED (layered depth), not observed"}).save(ctx.path("meshes", "scene_surface_completed.npz"))
        for kind, path in [("depth", ctx.workDir / "depth" / "depth.npz"), ("depth-preview", ctx.workDir / "depth" / "depth_preview.png"), ("pointcloud", ctx.workDir / "pointclouds" / "scene.ply"), ("calibration", ctx.workDir / "calibration" / "intrinsics.json")]:
            ctx.addArtifact(kind, path, "depth")
        return {"timings": scene.timings, "points": scene.points.count, "meshFaces": int(len(mesh.faces)), "occludedLayerFaces": int(len(layer.faces)) if layer is not None else 0, "note": "scene_surface holds visible surfaces only; scene_surface_completed adds the background behind occluders, labelled INTERPOLATED"}

    result = ctx.runStage("depth", depth)
    formats = [f for f in ctx.config["export"]["formats"] if f in ("glb", "ply", "obj")] or ["glb"]
    variants = [name for name in ("scene_surface_completed", "scene_surface") if (ctx.workDir / "meshes" / f"{name}.npz").exists()]
    exports = ctx.runStage("export", lambda: {name: exportStage(ctx, GeometryBundle.load(ctx.workDir / "meshes" / f"{name}.npz"), name, formats) for name in variants})
    return {"depth": result, "exports": exports}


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
        # Upright display: the SfM gauge is arbitrary, so "up" is the mean camera up and the first keyframe is the default viewpoint
        cameras = json.loads((ctx.workDir / "poses" / "cameras.json").read_text())
        if cameras:
            rotations = np.array([c["rotation"] for c in cameras.values()])
            first = cameras[min(cameras, key=lambda n: selected.index(n) if n in selected else len(selected))]
            mesh.metadata.update(viewUp=(-rotations[:, 1].mean(0)).tolist(), viewForward=rotations[:, 2].mean(0).tolist(), viewOrigin=(np.array(first["center"]) * mesh.metadata.get("cameraScale", 1.0)).tolist())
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
