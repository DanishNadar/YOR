from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from yor.core.representation import GeometryBundle
from yor.reconstruction.texture import PhotoCamera, sampleImage


def psnr(rendered: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    error = ((rendered[mask] - target[mask]) ** 2).mean()
    return float(10 * np.log10(255.0 ** 2 / max(error, 1e-12)))


def maskedSsim(rendered: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    _, ssimMap = structural_similarity(rendered.astype(np.float64), target.astype(np.float64), channel_axis=2, data_range=255.0, full=True)
    return float(ssimMap.mean(axis=2)[mask].mean())


# How well a single-view result reproduces its own input from the input camera: silhouette and colour on the seen side only
def singleViewConsistency(runDir: Path, name: str = "object", side: int = 512) -> dict:
    import trimesh

    sidecar = json.loads((runDir / "meshes" / f"{name}.geometry.json").read_text())
    projection = sidecar["metadata"].get("textureProjection")
    if projection is None:
        return {"error": "mesh has no capture camera (not a single-view result)"}
    image = cv2.cvtColor(cv2.imread(str(runDir / projection["image"])), cv2.COLOR_BGR2RGB)
    foreground = cv2.imread(str(runDir / projection["mask"]), cv2.IMREAD_GRAYSCALE) > 127
    target = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)
    targetMask = cv2.resize(foreground.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    camera = PhotoCamera(image, foreground, np.asarray(projection["cameraPosition"], float), np.asarray(projection["cameraUp"], float), float(projection["fovyDegrees"]))
    scale = float(projection["scale"])

    bundle = GeometryBundle.load(runDir / "meshes" / f"{name}_optimized.npz")
    hit, triangle, weights, _ = camera.cast(bundle.positions / scale, bundle.faces, side)
    union, overlap = (hit | targetMask).sum(), (hit & targetMask).sum()
    compared = hit & cv2.erode(targetMask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    vertexRender = np.einsum("hwk,hwkc->hwc", weights, bundle.get("colors")[bundle.faces[triangle]].astype(np.float64))
    result = {
        "silhouetteIou": float(overlap / max(union, 1)), "comparedPixels": int(compared.sum()), "renderSide": side,
        "vertexColourPsnr": psnr(vertexRender, target, compared), "vertexColourSsim": maskedSsim(vertexRender, target, compared),
    }
    glb = runDir / "meshes" / f"{name}.glb"
    textured = next(iter(trimesh.load(glb, force="scene").geometry.values()), None) if glb.exists() else None
    material = getattr(getattr(textured, "visual", None), "material", None)
    textureImage = getattr(material, "baseColorTexture", None)
    if textured is not None and textureImage is not None:
        texture = np.asarray(textureImage.convert("RGB")).astype(np.float32)
        faces = np.asarray(textured.faces)
        hitT, triangleT, weightsT, _ = camera.cast(np.asarray(textured.vertices) / scale, faces, side)
        uv = np.einsum("hwk,hwkc->hwc", weightsT, np.asarray(textured.visual.uv)[faces[triangleT]])
        size = texture.shape[0]
        textureRender = sampleImage(texture, (uv[..., 0] * size).ravel(), ((1 - uv[..., 1]) * size).ravel()).reshape(side, side, 3).astype(np.float64)
        comparedT = compared & hitT
        result.update({"texturePsnr": psnr(textureRender, target, comparedT), "textureSsim": maskedSsim(textureRender, target, comparedT), "textureSize": size})
    result["caveat"] = "the texture is projected from this photo, so colour scores measure fidelity on the seen side, not accuracy of unseen surfaces"
    return result
