from __future__ import annotations

import sys
import time
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from yor.core.representation import GeometryBundle, Provenance, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir

# TripoSR's conditioning camera (see tsr.utils.get_spherical_cameras with azimuth 0, elevation 0): x back, y right, z up
inputCameraPosition = np.array([1.9, 0.0, 0.0])
inputFovyDegrees = 40.0


# Drop-in for the torchmcubes C++ extension using PyMCubes, so no compiler or CUDA toolchain is needed
def installMarchingCubesShim() -> None:
    if "torchmcubes" in sys.modules:
        return
    import mcubes
    import torch

    def marching_cubes(volume, threshold):
        vertices, faces = mcubes.marching_cubes(volume.detach().cpu().numpy().astype(np.float64), float(threshold))
        # torchmcubes reports (x, y, z) with x indexing the last axis
        return torch.from_numpy(vertices[:, ::-1].copy()).float(), torch.from_numpy(faces.astype(np.int64))

    shim = types.ModuleType("torchmcubes")
    shim.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = shim


@dataclass
class TripoSrInput:
    image: Image.Image
    removeBackground: bool = True
    foregroundRatio: float = 0.85
    resolution: int = 256
    threshold: float = 25.0


class TripoSrAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.device = "cpu"
        self.rembgSession = None

    def load(self, device: str = "cpu") -> None:
        installMarchingCubesShim()
        sourcePath = str(thirdPartyDir() / "TripoSR")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        import torch
        from omegaconf import OmegaConf
        from tsr.system import TSR

        config = OmegaConf.load(modelDir() / "triposr" / "config.yaml")
        OmegaConf.resolve(config)
        self.model = TSR(config)
        state = torch.load(modelDir() / "triposr" / "model.ckpt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(remapVitKeys(state, set(self.model.state_dict())), strict=True)
        self.model.renderer.set_chunk_size(8192)
        self.model.to(device)
        self.device = device

    def preprocess(self, inputs: TripoSrInput) -> tuple[Image.Image, np.ndarray, dict]:
        from tsr.utils import remove_background, resize_foreground

        image = inputs.image.convert("RGBA") if inputs.removeBackground else inputs.image.convert("RGB")
        if inputs.removeBackground:
            import rembg

            if self.rembgSession is None:
                self.rembgSession = rembg.new_session("u2net")  # Apache-2.0; rembg default (BRIA RMBG-2.0) is non-commercial
            image = remove_background(image, self.rembgSession)
            frame = preparedFrame(np.asarray(image)[:, :, 3], inputs.foregroundRatio)
            image = resize_foreground(image, inputs.foregroundRatio)
            rgba = np.asarray(image).astype(np.float32) / 255.0
            alpha = rgba[:, :, 3:4]
            composite = rgba[:, :, :3] * alpha + (1 - alpha) * 0.5
            return Image.fromarray((composite * 255.0).astype(np.uint8)), (alpha[:, :, 0] > 0.5), frame
        return image, np.ones(image.size[::-1], dtype=bool), {"offsetX": 0, "offsetY": 0, "size": list(image.size)}

    def infer(self, prepared: Image.Image) -> Any:
        import torch

        with torch.no_grad():
            return self.model([prepared], device=self.device)

    def postprocess(self, sceneCodes: Any, resolution: int = 256, threshold: float = 25.0) -> GeometryBundle:
        import trimesh

        mesh = self.model.extract_mesh(sceneCodes, True, resolution=resolution, threshold=threshold)[0]
        trimesh.repair.fix_normals(mesh)
        bundle = GeometryBundle(np.asarray(mesh.vertices), np.asarray(mesh.faces), units=Units.ARBITRARY, coordinateFrame="triposr-object", modelRegistry=[f"triposr@{self.spec.weightsRevision}"])
        bundle.setAttribute("normals", np.asarray(mesh.vertex_normals))
        bundle.setAttribute("colors", np.asarray(mesh.visual.vertex_colors)[:, :3])
        visible = visibleFrom(mesh, inputCameraPosition)
        # Surfaces facing the photo are still model predictions (monocular); the far side is pure generative completion
        provenance = np.where(visible, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.GENERATIVE)).astype(np.uint8)
        bundle.setAttribute("provenance", provenance)
        bundle.setAttribute("uncertainty", np.where(visible, 0.3, 1.0))
        bundle.setAttribute("confidence", np.where(visible, 0.5, 0.15))
        bundle.metadata.update({"inputCameraPosition": inputCameraPosition.tolist(), "visibleFraction": float(visible.mean()), "uncertaintySemantics": "heuristic: visibility-based, not a calibrated posterior"})
        return bundle

    def run(self, inputs: TripoSrInput) -> tuple[GeometryBundle, dict]:
        started = time.perf_counter()
        prepared, mask, frame = self.preprocess(inputs)
        preprocessSeconds = time.perf_counter() - started
        codes = self.infer(prepared)
        inferSeconds = time.perf_counter() - started - preprocessSeconds
        bundle = self.postprocess(codes, inputs.resolution, inputs.threshold)
        timings = {"preprocessSeconds": preprocessSeconds, "inferenceSeconds": inferSeconds, "extractionSeconds": time.perf_counter() - started - preprocessSeconds - inferSeconds}
        bundle.metadata["timings"] = timings
        bundle.metadata["preparedImage"] = prepared
        bundle.metadata["preparedFrame"] = frame
        return bundle, {"mask": mask, "prepared": prepared, "frame": frame, **timings}

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["single-image"], "outputs": ["mesh", "vertex-colors", "uv-texture"], "metric": False, "texture": "vertex colours; export bakes a UV texture from the input photo (xatlas)"}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None, "device": self.device}


# Where tsr.utils.resize_foreground puts the original image: prepared pixel (u, v) is original pixel (u + offsetX, v + offsetY)
def preparedFrame(alpha: np.ndarray, ratio: float) -> dict:
    rows, columns = np.where(alpha > 0)
    top, bottom, left, right = rows.min(), rows.max(), columns.min(), columns.max()
    # Upstream crops [top:bottom, left:right] (end-exclusive), pads to a square, then pads to size / ratio
    height, width = bottom - top, right - left
    size = max(height, width)
    finalSize = int(size / ratio)
    outer = (finalSize - size) // 2
    return {"offsetX": int(left - (size - width) // 2 - outer), "offsetY": int(top - (size - height) // 2 - outer), "size": [finalSize, finalSize]}


# The checkpoint uses transformers<=4.4x ViT names; newer releases renamed encoder layers, so translate when needed
vitRenames = [
    (".encoder.layer.", ".layers."), (".attention.attention.query.", ".attention.q_proj."), (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."), (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."), (".output.dense.", ".mlp.fc2."),
]


def remapVitKeys(state: dict, expectedKeys: set[str]) -> dict:
    if all(k in expectedKeys for k in state):
        return state
    remapped = {}
    for key, value in state.items():
        newKey = key
        if key not in expectedKeys and key.startswith("image_tokenizer."):
            for old, new in vitRenames:
                newKey = newKey.replace(old, new)
        remapped[newKey] = value
    missing = expectedKeys - set(remapped)
    if missing:
        raise RuntimeError(f"TripoSR checkpoint incompatible with installed transformers; missing {sorted(missing)[:5]}")
    return remapped


# Vertex is visible if the ray from the camera hits it before any other face
def visibleFrom(mesh, cameraPosition: np.ndarray, tolerance: float = 1e-3) -> np.ndarray:
    vertices = np.asarray(mesh.vertices)
    directions = vertices - cameraPosition
    distances = np.linalg.norm(directions, axis=1)
    directions /= distances[:, None]
    origins = np.repeat(cameraPosition[None], len(vertices), axis=0)
    try:
        locations, rayIndex, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
    except Exception:
        facing = np.sum(np.asarray(mesh.vertex_normals) * -directions, axis=1) > 0
        return facing
    firstHit = np.full(len(vertices), np.inf)
    firstHit[rayIndex] = np.linalg.norm(locations - cameraPosition, axis=1)
    return firstHit >= distances - tolerance * max(1.0, distances.max())
