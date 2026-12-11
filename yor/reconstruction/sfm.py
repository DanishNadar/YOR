from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from yor.core.cameras import CameraPose, Intrinsics
from yor.core.representation import GeometryBundle, Provenance, Units


@dataclass
class SfmConfig:
    matcher: str = "auto"
    sequentialOverlap: int = 12
    exhaustiveLimit: int = 80
    maxImageSize: int = 1600
    maxFeatures: int = 8192
    singleCamera: bool = True
    cameraModel: str = "SIMPLE_RADIAL"
    numThreads: int = -1
    seed: int = 0
    maxRuntimeSeconds: float = -1


@dataclass
class RegisteredImage:
    name: str
    intrinsics: Intrinsics
    pose: CameraPose
    observations: int
    meanReprojectionError: float


@dataclass
class SfmResult:
    images: dict[str, RegisteredImage]
    points: GeometryBundle
    inputImages: int
    meanReprojectionError: float
    meanTrackLength: float
    runtimeSeconds: float
    matcher: str
    modelPath: str
    unregistered: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "registeredImages": len(self.images), "inputImages": self.inputImages, "unregistered": self.unregistered,
            "points3D": self.points.count, "meanReprojectionErrorPx": self.meanReprojectionError,
            "meanTrackLength": self.meanTrackLength, "runtimeSeconds": self.runtimeSeconds, "matcher": self.matcher,
        }


def rigidToPose(rigid) -> CameraPose:
    matrix = np.asarray(rigid.matrix())
    return CameraPose(matrix[:, :3].copy(), matrix[:, 3].copy())


def cameraToIntrinsics(camera) -> Intrinsics:
    return Intrinsics(float(camera.focal_length_x), float(camera.focal_length_y), float(camera.principal_point_x), float(camera.principal_point_y), int(camera.width), int(camera.height))


def chooseMatcher(imageCount: int, config: SfmConfig, ordered: bool) -> str:
    if config.matcher != "auto":
        return config.matcher
    if imageCount <= config.exhaustiveLimit:
        return "exhaustive"
    return "sequential" if ordered else "exhaustive"


# Incremental SfM with COLMAP via pycolmap: SIFT → matching → registration/triangulation/bundle adjustment
def runSfm(imageDir: Path, workDir: Path, config: SfmConfig, imageNames: list[str] | None = None, ordered: bool = False, onStage: Callable[[str], None] | None = None) -> SfmResult:
    import pycolmap

    imageDir, workDir = Path(imageDir), Path(workDir)
    workDir.mkdir(parents=True, exist_ok=True)
    database = workDir / "database.db"
    if database.exists():
        database.unlink()
    names = sorted(imageNames or [p.name for p in imageDir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if len(names) < 2:
        raise ValueError("structure from motion needs at least two images")
    pycolmap.set_random_seed(config.seed)
    started = time.perf_counter()
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = config.maxImageSize
    extraction.num_threads = config.numThreads
    extraction.sift.max_num_features = config.maxFeatures
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = config.cameraModel
    if onStage:
        onStage("features")
    pycolmap.extract_features(database, imageDir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE if config.singleCamera else pycolmap.CameraMode.AUTO, reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
    matcher = chooseMatcher(len(names), config, ordered)
    if onStage:
        onStage(f"matching:{matcher}")
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(database, device=pycolmap.Device.cpu)
    elif matcher == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = config.sequentialOverlap
        pycolmap.match_sequential(database, pairing_options=pairing, device=pycolmap.Device.cpu)
    else:
        raise ValueError(f"unknown matcher {matcher}")
    if onStage:
        onStage("mapping")
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = config.numThreads
    options.random_seed = config.seed
    if config.maxRuntimeSeconds > 0:
        options.max_runtime_seconds = config.maxRuntimeSeconds
    sparseDir = workDir / "sparse"
    sparseDir.mkdir(exist_ok=True)
    reconstructions = pycolmap.incremental_mapping(database, imageDir, sparseDir, options)
    if not reconstructions:
        raise RuntimeError("COLMAP could not register an initial image pair; check overlap, texture and blur")
    reconstruction = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    modelDir = sparseDir / "best"
    modelDir.mkdir(exist_ok=True)
    reconstruction.write(modelDir)
    result = reconstructionToResult(reconstruction, names, time.perf_counter() - started, matcher, modelDir)
    (workDir / "sfm_summary.json").write_text(json.dumps(result.summary(), indent=2))
    return result


def reconstructionToResult(reconstruction, inputNames: list[str], runtime: float, matcher: str, modelDir: Path) -> SfmResult:
    images: dict[str, RegisteredImage] = {}
    imageErrors: dict[int, list[float]] = {}
    positions, colors, errors, trackLengths, observationIds = [], [], [], [], []
    for pointId, point in reconstruction.points3D.items():
        positions.append(np.asarray(point.xyz))
        colors.append(np.asarray(point.color))
        errors.append(float(point.error))
        elements = point.track.elements
        trackLengths.append(len(elements))
        observationIds.append(pointId)
        for element in elements:
            imageErrors.setdefault(element.image_id, []).append(float(point.error))
    for imageId, image in reconstruction.images.items():
        if not image.has_pose:
            continue
        camera = reconstruction.cameras[image.camera_id]
        rigid = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        imageErrorList = imageErrors.get(imageId, [])
        images[image.name] = RegisteredImage(image.name, cameraToIntrinsics(camera), rigidToPose(rigid), int(image.num_points3D), float(np.mean(imageErrorList)) if imageErrorList else float("nan"))
    bundle = GeometryBundle(np.array(positions) if positions else np.zeros((0, 3)), coordinateFrame="sfm", units=Units.ARBITRARY, modelRegistry=["colmap"])
    if positions:
        bundle.setAttribute("colors", np.array(colors))
        bundle.fillProvenance(Provenance.TRIANGULATED)
        tracks = np.array(trackLengths)
        errorArray = np.array(errors)
        bundle.setAttribute("observationCount", tracks)
        # Uncertainty proxy in pixels: reprojection error shrinks with sqrt of track length
        bundle.setAttribute("uncertainty", errorArray / np.sqrt(np.maximum(tracks, 1)))
        bundle.setAttribute("confidence", np.clip(1 - np.exp(-(tracks - 1) / 3.0), 0, 1) * np.exp(-errorArray / 2.0))
        bundle.setAttribute("sourceId", np.array(observationIds))
    unregistered = [n for n in inputNames if n not in images]
    return SfmResult(images, bundle, len(inputNames), float(reconstruction.compute_mean_reprojection_error()), float(reconstruction.compute_mean_track_length()) if positions else 0.0, runtime, matcher, str(modelDir), unregistered)


def writeCameras(result: SfmResult, path: Path) -> None:
    payload = {
        name: {"intrinsics": asdict(image.intrinsics), "rotation": image.pose.rotation.tolist(), "translation": image.pose.translation.tolist(), "center": image.pose.center.tolist(), "observations": image.observations, "meanReprojectionErrorPx": image.meanReprojectionError}
        for name, image in result.images.items()
    }
    Path(path).write_text(json.dumps(payload, indent=1))
