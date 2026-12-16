# Single-view study: cached TripoSR and MoGe-2 per image, every post-processing variant timed and scored (3D metrics where ground truth exists)
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from yor.core.representation import GeometryBundle, Provenance
from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
from yor.reconstruction.texture import PhotoCamera

root = Path(__file__).resolve().parents[1]
publicImages = {"chair": "third_party/TripoSR/examples/chair.png", "robot": "third_party/TripoSR/examples/robot.png", "hamburger": "third_party/TripoSR/examples/hamburger.png"}
groundTruthImages = ["armadillo", "bunny", "helmet", "monkey"]
up = np.array([0.0, 0.0, 1.0])

geometryVariants = {
    "raw": {"smooth": 0, "subdivisions": 0, "strength": 0.0},
    "smooth": {"smooth": 2, "subdivisions": 0, "strength": 0.0},
    "relief-s0": {"smooth": 2, "subdivisions": 0, "strength": 1.0, "model": "moge2-vits", "resolution": 1024},
    "relief-s1": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vits", "resolution": 1024},
    "relief-s1-vitl": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024},
    "relief-s2-vitl": {"smooth": 2, "subdivisions": 2, "strength": 1.0, "model": "moge2-vitl", "resolution": 1536},
    "full": {"smooth": 2, "subdivisions": 2, "strength": 1.0, "model": "moge2-vitl", "resolution": 1536, "unseenSmooth": 10},
}
sensitivityVariants = {
    "strength-0.5": {"smooth": 2, "subdivisions": 1, "strength": 0.5, "model": "moge2-vitl", "resolution": 1024},
    "strength-1.5": {"smooth": 2, "subdivisions": 1, "strength": 1.5, "model": "moge2-vitl", "resolution": 1024},
    "band-0.01": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "band": 0.01},
    "band-0.04": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "band": 0.04},
    "no-smooth": {"smooth": 0, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024},
    "band-0.08": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "band": 0.08},
    "band-0.25": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "band": 0.25},
    "unseen-smooth-10": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "unseenSmooth": 10},
    "unseen-smooth-25": {"smooth": 2, "subdivisions": 1, "strength": 1.0, "model": "moge2-vitl", "resolution": 1024, "unseenSmooth": 25},
}
textureVariants = {
    "vertex": None,
    "photo-2048": {"size": 2048},
    "photo-4096": {"size": 4096},
    "photo-l1-2048": {"size": 2048, "synthesis": {"enabled": True, "adversarial": False}},
    "photo-adversarial-2048": {"size": 2048, "synthesis": {"enabled": True, "adversarial": True}},
}


def timed(fn):
    from yor.pipeline.context import MemorySampler

    started = time.perf_counter()
    with MemorySampler() as sampler:
        result = fn()
    return result, {"seconds": round(time.perf_counter() - started, 3), "peakRssBytes": int(sampler.peak)}


def inputCamera(side: int, image: np.ndarray | None = None, mask: np.ndarray | None = None) -> PhotoCamera:
    image = np.zeros((side, side, 3), np.uint8) if image is None else image
    return PhotoCamera(image, np.ones(image.shape[:2], bool) if mask is None else mask, inputCameraPosition, up, inputFovyDegrees)


# TripoSR once per image and marching-cubes resolution
def triposrBase(name: str, imagePath: Path, resolution: int, outputDir: Path) -> dict:
    from PIL import Image

    from yor.models.adapters.triposr import TripoSrInput
    from yor.models.registry import getAdapter

    folder = outputDir / name / f"r{resolution}"
    if (folder / "triposr.npz").exists():
        return json.loads((folder / "base.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    (bundle, info), cost = timed(lambda: getAdapter("triposr").run(TripoSrInput(Image.open(imagePath), resolution=resolution)))
    bundle.metadata.pop("preparedImage", None)
    bundle.save(folder / "triposr.npz")
    info["prepared"].save(folder / "prepared.png")
    cv2.imwrite(str(folder / "foreground.png"), info["mask"].astype(np.uint8) * 255)
    record = {"frame": info["frame"], "timings": {k: v for k, v in info.items() if k.endswith("Seconds")}, **cost, "vertices": int(bundle.count), "faces": int(len(bundle.faces))}
    (folder / "base.json").write_text(json.dumps(record, indent=1))
    return record


def depthBase(name: str, imagePath: Path, model: str, maxSide: int, outputDir: Path) -> dict:
    from yor.models.registry import getAdapter

    path = outputDir / name / f"depth-{model}-{maxSide}.npz"
    if path.exists():
        data = np.load(path)
        return {"distance": data["distance"], "originalSize": tuple(data["originalSize"]), **json.loads(str(data["record"]))}
    image = cv2.cvtColor(cv2.imread(str(imagePath)), cv2.COLOR_BGR2RGB)
    scene, cost = timed(lambda: getAdapter(model).run(image, resolutionLevel=9, maxSide=maxSide))
    distance = np.full(scene.mask.shape, np.nan, np.float32)
    distance[scene.mask] = np.linalg.norm(scene.points.positions, axis=1)
    record = {"model": model, "maxSide": maxSide, **cost}
    np.savez_compressed(path, distance=distance, originalSize=np.array([image.shape[1], image.shape[0]]), record=json.dumps(record))
    return {"distance": distance, "originalSize": (image.shape[1], image.shape[0]), **record}


def buildGeometry(base: GeometryBundle, frame: dict, foreground: np.ndarray, depth: dict | None, spec: dict) -> tuple[GeometryBundle, GeometryBundle, dict]:
    from yor.reconstruction.fabrication import smooth
    from yor.reconstruction.relief import displaceAlongRays, reliefField, resampleToPrepared, smoothUnseen, subdivideMidpoint

    timings, stats = {}, {}
    started = time.perf_counter()
    coarse = smooth(base, spec["smooth"]) if spec["smooth"] else base
    timings["smoothSeconds"] = time.perf_counter() - started
    started = time.perf_counter()
    mesh = coarse
    for _ in range(spec["subdivisions"]):
        mesh = subdivideMidpoint(mesh)
    mesh.setAttribute("reliefRatio", np.ones(mesh.count))
    timings["subdivideSeconds"] = time.perf_counter() - started
    if spec["strength"] > 0 and depth is not None:
        started = time.perf_counter()
        side = spec["resolution"]
        camera = inputCamera(side)
        _, _, _, modelDistance = camera.cast(coarse.positions, coarse.faces, side)
        photoDistance = resampleToPrepared(depth["distance"], depth["originalSize"], frame, side)
        mask = cv2.resize(foreground.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
        change, weight, stats = reliefField(modelDistance, photoDistance, mask, spec.get("band", 0.02))
        if stats.get("applied"):
            diagonal = float(np.linalg.norm(np.ptp(coarse.positions, axis=0)))
            positions, ratio = displaceAlongRays(mesh.positions, mesh.faces, camera, change, weight, modelDistance, spec["strength"], 0.03 * diagonal)
            mesh = GeometryBundle(positions, mesh.faces, dict(mesh.attributes), mesh.coordinateFrame, mesh.units, mesh.metricCalibrated, mesh.scaleSource, list(mesh.modelRegistry), dict(mesh.metadata))
            mesh.setAttribute("reliefRatio", ratio)
        timings["reliefSeconds"] = time.perf_counter() - started
    if spec.get("unseenSmooth"):
        started = time.perf_counter()
        mesh = smoothUnseen(mesh, spec["unseenSmooth"])
        timings["unseenSmoothSeconds"] = time.perf_counter() - started
    return coarse, mesh, {"timings": {k: round(v, 3) for k, v in timings.items()}, "relief": stats, "vertices": int(mesh.count), "faces": int(len(mesh.faces))}


def silhouetteIou(mesh: GeometryBundle, foreground: np.ndarray, side: int = 512) -> float:
    hit, _, _, _ = inputCamera(side).cast(mesh.positions, mesh.faces, side)
    target = cv2.resize(foreground.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    return float((hit & target).sum() / max((hit | target).sum(), 1))


# Similarity ICP from the input-camera frame (a few yaw/pitch seeds), then surface metrics against the ground-truth mesh
def groundTruthMetrics(mesh: GeometryBundle, referenceDir: Path, samples: int = 200000) -> dict:
    import open3d as o3d
    import trimesh
    from scipy.spatial.transform import Rotation

    reference = trimesh.load(referenceDir / "reference.ply", force="mesh")
    camera = json.loads((referenceDir / "camera.json").read_text())
    rng = np.random.default_rng(0)
    predicted = trimesh.Trimesh(mesh.positions, mesh.faces, process=False)
    predictedPoints, predictedFaces = trimesh.sample.sample_surface(predicted, samples, seed=1)
    referencePoints, referenceFaces = trimesh.sample.sample_surface(reference, samples, seed=2)
    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(predictedPoints[rng.choice(samples, 30000, replace=False)]))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(referencePoints[rng.choice(samples, 30000, replace=False)]))
    diagonal = float(np.linalg.norm(np.ptp(reference.vertices, axis=0)))
    scale = np.sqrt(((np.asarray(target.points) - np.asarray(target.points).mean(0)) ** 2).sum(1).mean() / ((np.asarray(source.points) - np.asarray(source.points).mean(0)) ** 2).sum(1).mean())
    best = None
    for yaw in (-20, -10, 0, 10, 20):
        for pitch in (-15, 0, 15):
            rotation = Rotation.from_euler("zy", [yaw, pitch], degrees=True).as_matrix()
            initial = np.eye(4)
            initial[:3, :3] = scale * rotation
            initial[:3, 3] = np.asarray(target.points).mean(0) - scale * rotation @ np.asarray(source.points).mean(0)
            result = o3d.pipelines.registration.registration_icp(source, target, 0.05 * diagonal, initial, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
            if best is None or result.fitness > best.fitness or (result.fitness == best.fitness and result.inlier_rmse < best.inlier_rmse):
                best = result
    refined = o3d.pipelines.registration.registration_icp(source, target, 0.02 * diagonal, best.transformation, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
    transform = np.asarray(refined.transformation)
    linear = transform[:3, :3]
    aligned = predictedPoints @ linear.T + transform[:3, 3]
    alignedNormals = predicted.face_normals[predictedFaces] @ linear.T
    alignedNormals /= np.linalg.norm(alignedNormals, axis=1, keepdims=True)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(reference.vertices, np.float32)), o3d.core.Tensor(np.asarray(reference.faces, np.uint32)))
    closest = scene.compute_closest_points(o3d.core.Tensor(aligned.astype(np.float32)))
    accuracy = np.linalg.norm(closest["points"].numpy() - aligned, axis=1)
    normalAgreement = np.abs((closest["primitive_normals"].numpy() * alignedNormals).sum(1))
    predictedScene = o3d.t.geometry.RaycastingScene()
    predictedScene.add_triangles(o3d.core.Tensor((mesh.positions @ linear.T + transform[:3, 3]).astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    completeness = np.linalg.norm(predictedScene.compute_closest_points(o3d.core.Tensor(referencePoints.astype(np.float32)))["points"].numpy() - referencePoints, axis=1)

    # Front = reference surface the input camera saw (ray-cast visibility from the ground-truth eye)
    eye = np.array(camera["eye"], float)
    directions = referencePoints - eye
    lengths = np.linalg.norm(directions, axis=1)
    rays = np.concatenate([np.broadcast_to(eye, directions.shape), directions / lengths[:, None]], axis=1).astype(np.float32)
    seen = np.abs(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy() - lengths) < 1e-3 * diagonal
    closestReference = scene.compute_closest_points(o3d.core.Tensor(aligned.astype(np.float32)))["primitive_ids"].numpy()
    referenceSeenFace = np.zeros(len(reference.faces), bool)
    referenceSeenFace[referenceFaces[seen]] = True
    predictedFront = referenceSeenFace[closestReference]
    result = {"diagonal": diagonal, "icpFitness": float(refined.fitness)}
    for label, threshold in (("1%", 0.01), ("2%", 0.02), ("5%", 0.05)):
        precision = float((accuracy < threshold * diagonal).mean())
        recall = float((completeness < threshold * diagonal).mean())
        result[f"fScore@{label}"] = 2 * precision * recall / max(precision + recall, 1e-12)
        frontPrecision = float((accuracy[predictedFront] < threshold * diagonal).mean()) if predictedFront.any() else float("nan")
        frontRecall = float((completeness[seen] < threshold * diagonal).mean())
        result[f"frontFScore@{label}"] = 2 * frontPrecision * frontRecall / max(frontPrecision + frontRecall, 1e-12)
    result.update({
        "chamferL1Pct": float(100 * (accuracy.mean() + completeness.mean()) / 2 / diagonal),
        "frontChamferL1Pct": float(100 * (accuracy[predictedFront].mean() + completeness[seen].mean()) / 2 / diagonal),
        "normalConsistency": float(normalAgreement.mean()), "frontNormalConsistency": float(normalAgreement[predictedFront].mean()),
        "frontNormalErrorDeg": float(np.degrees(np.arccos(np.clip(normalAgreement[predictedFront], 0, 1))).mean()),
    })
    return result


# Lambert-shaded ray-cast render (grey clay) that shows geometry only
def shadedRender(mesh: GeometryBundle, eye: np.ndarray, side: int = 640) -> np.ndarray:
    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), eye, up, inputFovyDegrees)
    hit, triangle, _, _ = camera.cast(mesh.positions, mesh.faces, side)
    triangles = mesh.positions[mesh.faces[triangle]]
    normals = np.cross(triangles[..., 1, :] - triangles[..., 0, :], triangles[..., 2, :] - triangles[..., 0, :])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    right, cameraUp, forward = camera.axes()
    normals = np.where((normals @ forward)[..., None] > 0, -normals, normals)
    key = -forward * 0.6 + cameraUp * 0.6 - right * 0.5
    fill = -forward * 0.8 + right * 0.6
    shade = 0.18 + 0.62 * np.clip(normals @ (key / np.linalg.norm(key)), 0, 1) + 0.25 * np.clip(normals @ (fill / np.linalg.norm(fill)), 0, 1)
    image = np.full((side, side, 3), 255.0)
    image[hit] = (np.clip(shade, 0, 1)[..., None] * np.array([214, 210, 202]))[hit]
    return image.astype(np.uint8)


def texturedRender(positions: np.ndarray, faces: np.ndarray, uvs: np.ndarray, texture: np.ndarray, eye: np.ndarray, side: int = 640) -> np.ndarray:
    from yor.reconstruction.texture import sampleImage

    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), eye, up, inputFovyDegrees)
    hit, triangle, weights, _ = camera.cast(positions, faces, side)
    uv = np.einsum("hwk,hwkc->hwc", weights, uvs[faces[triangle]])
    size = texture.shape[0]
    image = sampleImage(texture.astype(np.float32), (uv[..., 0] * size).ravel(), ((1 - uv[..., 1]) * size).ravel()).reshape(side, side, 3)
    return np.where(hit[..., None], image, 255).astype(np.uint8)


def vertexRender(mesh: GeometryBundle, colors: np.ndarray, eye: np.ndarray, side: int = 640) -> np.ndarray:
    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), eye, up, inputFovyDegrees)
    hit, triangle, weights, _ = camera.cast(mesh.positions, mesh.faces, side)
    image = np.einsum("hwk,hwkc->hwc", weights, colors[mesh.faces[triangle]].astype(np.float64))
    return np.where(hit[..., None], image, 255).astype(np.uint8)


def views() -> dict[str, np.ndarray]:
    radius = float(np.linalg.norm(inputCameraPosition))
    at = lambda degrees, height=0.0: np.array([radius * np.cos(np.radians(degrees)), radius * np.sin(np.radians(degrees)), height])
    return {"front": inputCameraPosition.copy(), "side45": at(45, 0.35), "side90": at(90, 0.2), "back": at(180, 0.3)}


def frontPhotoScores(positions: np.ndarray, faces: np.ndarray, render, prepared: np.ndarray, foreground: np.ndarray, side: int = 512) -> dict:
    from yor.evaluation.photometric import maskedSsim, psnr

    image = render(side).astype(np.float64)
    hit, _, _, _ = inputCamera(side).cast(positions, faces, side)
    target = cv2.resize(prepared, (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)
    mask = hit & cv2.erode(cv2.resize(foreground.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)).astype(bool)
    return {"frontPsnr": psnr(image, target, mask), "frontSsim": maskedSsim(image, target, mask)}


def runImage(name: str, imagePath: Path, outputDir: Path, resolutions: list[int], referenceDir: Path | None, sensitivity: bool, synthesisConfig: dict, holdout: bool) -> dict:
    from yor.reconstruction.export import exportMesh
    from yor.reconstruction.synthesis import holdoutEvaluation, synthesizeViews
    from yor.reconstruction.texture import prepareTexels, shadeTexels, transferAtlas

    record: dict = {"name": name, "image": str(imagePath), "groundTruth": referenceDir is not None, "resolutions": {}}
    renderDir = outputDir / name / "renders"
    renderDir.mkdir(parents=True, exist_ok=True)
    depths = {}
    for model, maxSide in (("moge2-vits", 1024), ("moge2-vitl", 1600)):
        depth = depthBase(name, imagePath, model, maxSide, outputDir)
        depths[model] = depth
        record.setdefault("depth", {})[model] = {"seconds": depth["seconds"], "peakRssBytes": depth["peakRssBytes"]}
    for resolution in resolutions:
        base = triposrBase(name, imagePath, resolution, outputDir)
        folder = outputDir / name / f"r{resolution}"
        raw = GeometryBundle.load(folder / "triposr.npz")
        prepared = cv2.cvtColor(cv2.imread(str(folder / "prepared.png")), cv2.COLOR_BGR2RGB)
        foreground = cv2.imread(str(folder / "foreground.png"), cv2.IMREAD_GRAYSCALE) > 127
        entry = {"base": base, "geometry": {}, "texture": {}}
        variants = dict(geometryVariants) if resolution == resolutions[0] else {k: geometryVariants[k] for k in ("raw", "full")}
        if sensitivity and resolution == resolutions[0]:
            variants.update(sensitivityVariants)
        built = {}
        for variantName, spec in variants.items():
            (coarse, mesh, info), cost = timed(lambda: buildGeometry(raw, base["frame"], foreground, depths.get(spec.get("model", "moge2-vits")), spec))
            info.update({"seconds": cost["seconds"], "silhouetteIou": silhouetteIou(mesh, foreground)})
            if referenceDir is not None:
                info["groundTruth"] = groundTruthMetrics(mesh, referenceDir)
            entry["geometry"][variantName] = info
            built[variantName] = (coarse, mesh)
            if variantName in ("raw", "relief-s1-vitl", "relief-s2-vitl", "full"):
                for viewName, eye in views().items():
                    cv2.imwrite(str(renderDir / f"r{resolution}-{variantName}-clay-{viewName}.png"), shadedRender(mesh, eye))
            print(f"{name} r{resolution} {variantName}: {info['seconds']:.1f}s " + (f"F@1% {info['groundTruth']['fScore@1%']:.3f} frontNC {info['groundTruth']['frontNormalConsistency']:.3f}" if referenceDir else f"IoU {info['silhouetteIou']:.3f}"), flush=True)
        if resolution != resolutions[0]:
            record["resolutions"][resolution] = entry
            continue

        coarse, mesh = built["full"]
        camera = inputCamera(prepared.shape[0], prepared, foreground)
        colors, provenance = coarse.get("colors"), coarse.get("provenance")
        entry["texture"]["vertex"] = frontPhotoScores(mesh.positions, mesh.faces, lambda side: vertexRender(mesh, mesh.get("colors"), inputCameraPosition, side), prepared, foreground)
        for viewName, eye in views().items():
            cv2.imwrite(str(renderDir / f"vertex-{viewName}.png"), cv2.cvtColor(vertexRender(mesh, mesh.get("colors"), eye), cv2.COLOR_RGB2BGR))
        texelCache = {}
        onSurface = inputCameraPosition + (mesh.positions - inputCameraPosition) / mesh.get("reliefRatio")[:, None]
        for textureName, spec in textureVariants.items():
            if spec is None:
                continue
            size = spec["size"]
            if size not in texelCache:
                texelCache[size] = timed(lambda: prepareTexels(coarse.positions, coarse.faces, size))
            texels, atlasCost = texelCache[size]
            started = time.perf_counter()
            baked = shadeTexels(texels, colors, provenance, camera)
            info = {"atlasSeconds": atlasCost["seconds"], "atlasPeakRssBytes": atlasCost["peakRssBytes"], "photoTexelFraction": baked.photoFraction}
            if spec.get("synthesis"):
                toned = np.clip(colors * np.array(baked.toneGain) + np.array(baked.toneOffset), 0, 255)
                synthesisViews, info["synthesis"] = synthesizeViews(coarse.positions, coarse.faces, toned, camera, {**synthesisConfig, **spec["synthesis"]})
                baked = shadeTexels(texels, colors, provenance, camera, synthesisViews)
            info["shadeSeconds"] = round(time.perf_counter() - started, 3)
            transferred, transferCost = timed(lambda: transferAtlas(baked, coarse.positions, coarse.faces, mesh.positions, mesh.faces, onSurface))
            info["transferSeconds"] = transferCost["seconds"]
            uvs, texture = transferred.uvs, transferred.image
            positions = mesh.positions[transferred.vertexMap]
            info.update(frontPhotoScores(positions, transferred.faces, lambda side: texturedRender(positions, transferred.faces, uvs, texture, inputCameraPosition, side), prepared, foreground))
            for viewName, eye in views().items():
                cv2.imwrite(str(renderDir / f"{textureName}-{viewName}.png"), cv2.cvtColor(texturedRender(positions, transferred.faces, uvs, texture, eye), cv2.COLOR_RGB2BGR))
            entry["texture"][textureName] = info
            if textureName in ("photo-4096", "photo-adversarial-2048"):
                exportDir = outputDir / name / "models"
                final = GeometryBundle(mesh.positions, mesh.faces, {k: v for k, v in mesh.attributes.items() if k != "reliefRatio"}, "triposr-object", metadata={"inputCameraPosition": inputCameraPosition.tolist()})
                exportMesh(final, exportDir / f"{name}-{textureName}", ["glb"], transferred)
                exportMesh(final, exportDir / f"{name}-geometry", ["ply", "stl"])
            print(f"{name} texture {textureName}: front PSNR {info['frontPsnr']:.2f} SSIM {info['frontSsim']:.3f}", flush=True)
        if holdout:
            toned = np.clip(colors * np.array(baked.toneGain) + np.array(baked.toneOffset), 0, 255)
            evaluation, cost = timed(lambda: holdoutEvaluation(coarse.positions, coarse.faces, toned, camera, synthesisConfig))
            images = evaluation.pop("images")
            for key in ("model", "l1", "adversarial", "photo"):
                cv2.imwrite(str(renderDir / f"holdout-{key}.png"), cv2.cvtColor(np.clip(images[key], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(renderDir / "holdout-test-mask.png"), images["test"].astype(np.uint8) * 255)
            entry["holdout"] = {**evaluation, **cost}
            print(f"{name} holdout: " + ", ".join(f"{k} PSNR {evaluation[k]['psnr']:.2f} HF {evaluation[k]['highFrequencyRatio']:.2f} SWD {evaluation[k]['patchSwd']:.1f}" for k in ("model", "l1", "adversarial")), flush=True)
        record["resolutions"][resolution] = entry
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "runs" / "study" / "single-view")
    parser.add_argument("--image", action="append", default=[], help="extra input as name=path (kept local; never uploaded)")
    parser.add_argument("--only", default="", help="comma-separated image names")
    parser.add_argument("--resolutions", default="256,320")
    parser.add_argument("--iterations", type=int, default=600)
    args = parser.parse_args()
    images = {name: (root / "data" / "single-view-gt" / name / "image.png", root / "data" / "single-view-gt" / name) for name in groundTruthImages}
    images.update({name: (root / path, None) for name, path in publicImages.items()})
    images.update({entry.split("=", 1)[0]: (Path(entry.split("=", 1)[1]), None) for entry in args.image})
    selected = [n for n in images if not args.only or n in args.only.split(",")]
    resolutions = [int(r) for r in args.resolutions.split(",")]
    synthesisConfig = {"side": 768, "iterations": args.iterations, "batch": 8, "crop": 64, "width": 32, "blocks": 4}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in selected:
        imagePath, referenceDir = images[name]
        started = time.perf_counter()
        record = runImage(name, imagePath, args.output, resolutions, referenceDir, referenceDir is not None, synthesisConfig, holdout=True)
        record["totalSeconds"] = round(time.perf_counter() - started, 1)
        (args.output / name / "results.json").write_text(json.dumps(record, indent=1, default=float))
        print(f"== {name} done in {record['totalSeconds']} s", flush=True)
