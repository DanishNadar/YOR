from __future__ import annotations

import sys
import time
import types
from typing import Any

import numpy as np
from PIL import Image

from yor.core.representation import GeometryBundle, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir


# TripoSG imports diso (CUDA marching cubes) at module level; YOR only uses the skimage path, so a stub that fails loudly is enough
def installDisoStub() -> None:
    if "diso" in sys.modules:
        return
    stub = types.ModuleType("diso")

    class DiffDMC:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("diso is CUDA-only; YOR extracts TripoSG surfaces with skimage marching cubes")

    stub.DiffDMC = DiffDMC
    sys.modules["diso"] = stub


class LatentsReady(Exception):
    pass


# Stands in for upstream's surface extraction so denoising stops at the latents; YOR decodes them itself
def stopAtLatents(*args, **kwargs):
    raise LatentsReady()


# Coarse-to-fine occupancy decoding on CPU: a dense coarse grid, then the decoder is queried only where the upsampled
# field changes sign nearby; everywhere else keeps the interpolated value, whose sign is already settled
def decodeOccupancy(decode, coarseDepth: int, finalDepth: int, bound: float = 1.005, chunk: int = 200000, progress=None) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    def query(points: torch.Tensor) -> torch.Tensor:
        values = [decode(points[i:i + chunk][None]).reshape(-1) for i in range(0, len(points), chunk)]
        return torch.cat(values).float()

    size = 2 ** coarseDepth + 1
    axis = torch.linspace(-bound, bound, size)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    field = query(grid).reshape(size, size, size)
    queried = int(grid.shape[0])
    for depth in range(coarseDepth + 1, finalDepth + 1):
        size = 2 ** depth + 1
        field = F.interpolate(field[None, None], size=(size, size, size), mode="trilinear", align_corners=True)[0, 0]
        positive = (field > 0).float()[None, None]
        anyPositive = F.max_pool3d(positive, 3, 1, 1)
        anyNegative = F.max_pool3d(1 - positive, 3, 1, 1)
        band = F.max_pool3d(anyPositive * anyNegative, 3, 1, 1)[0, 0] > 0
        index = torch.nonzero(band, as_tuple=False)
        points = index.float() / (size - 1) * 2 * bound - bound
        field[index[:, 0], index[:, 1], index[:, 2]] = query(points)
        queried += int(len(index))
        if progress is not None:
            progress(depth, finalDepth)
    return field.numpy(), queried


# TripoSG's training framing# TripoSG's training framing: foreground on white, cropped to its box and padded by 10% of the long side
def triposgInput(prepared: Image.Image, mask: np.ndarray, paddingRatio: float = 0.1) -> Image.Image:
    rgb = np.asarray(prepared.convert("RGB")).astype(np.float32)
    rgb[~mask] = 255.0
    rows, columns = np.where(mask)
    crop = rgb[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    height, width = crop.shape[:2]
    side = int(max(height, width) * (1 + 2 * paddingRatio))
    canvas = np.full((side, side, 3), 255.0, np.float32)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top:top + height, left:left + width] = crop
    return Image.fromarray(canvas.astype(np.uint8))


class TripoSgAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.pipeline = None
        self.device = "cpu"

    def load(self, device: str = "cpu") -> None:
        installDisoStub()
        sourcePath = str(thirdPartyDir() / "TripoSG")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        import torch
        from diffusers.models import normalization

        # Newer diffusers dropped its LayerNorm alias; it was torch's LayerNorm on every torch YOR supports
        if not hasattr(normalization, "LayerNorm"):
            normalization.LayerNorm = torch.nn.LayerNorm
        import triposg.schedulers.scheduling_rectified_flow  # noqa: F401 (diffusers only loads components from modules already imported)
        from triposg.pipelines import pipeline_triposg

        pipeline_triposg.hierarchical_extract_geometry = stopAtLatents
        self.pipeline = pipeline_triposg.TripoSGPipeline.from_pretrained(str(modelDir() / "triposg"), torch_dtype=torch.float32).to(device)
        self.device = device

    def generateLatents(self, image: Image.Image, steps: int = 50, guidance: float = 7.0, seed: int = 0, progress=None) -> np.ndarray:
        import torch

        captured = {}

        def callback(pipeline, index, timestep, kwargs):
            captured["latents"] = kwargs["latents"]
            if progress is not None:
                progress(index + 1, steps)
            return kwargs

        try:
            with torch.no_grad():
                self.pipeline(image=image, num_inference_steps=steps, guidance_scale=guidance, generator=torch.Generator(device=self.device).manual_seed(seed), use_flash_decoder=False, callback_on_step_end=callback)
        except LatentsReady:
            pass
        return captured["latents"].detach().cpu().numpy()

    def decode(self, latents: np.ndarray, coarseDepth: int = 6, octreeDepth: int = 8, bound: float = 1.005, progress=None) -> tuple[GeometryBundle, dict]:
        import torch
        import trimesh
        from skimage import measure

        started = time.perf_counter()
        z = torch.from_numpy(latents).to(self.device, torch.float32)
        with torch.no_grad():
            field, queried = decodeOccupancy(lambda points: self.pipeline.vae.decode(z, sampled_points=points).sample, coarseDepth, octreeDepth, bound, progress=progress)
        if not (field.min() < 0 < field.max()):
            raise RuntimeError("TripoSG produced no surface (the occupancy field has no zero crossing)")
        vertices, faces, _, _ = measure.marching_cubes(field, 0.0, method="lewiner")
        vertices = vertices / (field.shape[0] - 1) * 2 * bound - bound
        mesh = trimesh.Trimesh(vertices, faces, process=True)
        # Keep the largest shell: floating specks from the occupancy field are not part of the object
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            mesh = max(parts, key=lambda part: len(part.faces))
        trimesh.repair.fix_normals(mesh)
        bundle = GeometryBundle(np.asarray(mesh.vertices), np.asarray(mesh.faces), units=Units.ARBITRARY, coordinateFrame="triposg-object", modelRegistry=[f"triposg@{self.spec.weightsRevision}"])
        return bundle, {"decodeSeconds": time.perf_counter() - started, "decoderQueries": queried, "gridResolution": int(field.shape[0] - 1)}

    # A cheap check of a sampled shape on a coarse grid: a healthy object is one solid piece; failed samples are thin shells in many fragments
    def fieldHealth(self, latents: np.ndarray, size: int = 33, bound: float = 1.005) -> dict:
        import torch
        from scipy import ndimage

        z = torch.from_numpy(latents).to(self.device, torch.float32)
        axis = torch.linspace(-bound, bound, size)
        grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3)
        with torch.no_grad():
            field = self.pipeline.vae.decode(z, sampled_points=grid).sample.reshape(size, size, size).float().numpy()
        inside = field < 0
        labels, count = ndimage.label(inside)
        sizes = np.bincount(labels.ravel())[1:]
        largestShare = float(sizes.max() / inside.sum()) if count else 0.0
        return {"gridResolution": size - 1, "insideFraction": float(inside.mean()), "components": int(count), "largestShare": largestShare}

    def run(self, image: Image.Image, steps: int = 50, guidance: float = 7.0, seed: int = 0, octreeDepth: int = 8, progress=None) -> tuple[GeometryBundle, dict]:
        started = time.perf_counter()
        latents = self.generateLatents(image, steps, guidance, seed, progress)
        sampling = time.perf_counter() - started
        bundle, timings = self.decode(latents, octreeDepth=octreeDepth)
        timings = {"samplingSeconds": sampling, **timings}
        bundle.metadata["timings"] = timings
        return bundle, {**timings, "latents": latents}

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["single-image"], "outputs": ["mesh"], "metric": False, "texture": "none (YOR projects the photo)"}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.pipeline is not None, "device": self.device}
