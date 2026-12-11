from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from yor.core.cameras import CameraPose, Intrinsics
from yor.core.representation import GeometryBundle, Provenance, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir


@dataclass
class FeedForwardResult:
    names: list[str]
    poses: dict[str, CameraPose]
    intrinsics: dict[str, Intrinsics]
    depth: np.ndarray
    depthConfidence: np.ndarray
    points: GeometryBundle
    timings: dict


# VGGT-1B feed-forward cameras + depth; weights are CC-BY-NC-4.0 so the registry gates it behind YOR_ALLOW_NONCOMMERCIAL
class VggtAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.device = "cpu"

    def load(self, device: str = "cpu") -> None:
        import torch

        sourcePath = str(thirdPartyDir() / "vggt")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        from vggt.models.vggt import VGGT

        model = VGGT()
        model.load_state_dict(torch.load(modelDir() / self.spec.modelId / "model.pt", map_location="cpu"))
        self.model = model.to(device).eval()
        self.device = device

    def preprocess(self, imagePaths: list[Path]) -> Any:
        from vggt.utils.load_fn import load_and_preprocess_images

        return load_and_preprocess_images([str(p) for p in imagePaths]).to(self.device)

    def infer(self, images: Any) -> dict:
        import torch

        dtype = torch.bfloat16 if self.device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad():
            if self.device.startswith("cuda"):
                with torch.autocast("cuda", dtype=dtype):
                    return self.model(images)
            return self.model(images)

    def postprocess(self, raw: dict, images: Any, names: list[str], minConfidence: float = 3.0) -> FeedForwardResult:
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        extrinsic, intrinsic = pose_encoding_to_extri_intri(raw["pose_enc"], images.shape[-2:])
        extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
        intrinsic = intrinsic.squeeze(0).float().cpu().numpy()
        depth = raw["depth"].squeeze(0).float().cpu().numpy()
        confidence = raw["depth_conf"].squeeze(0).float().cpu().numpy()
        worldPoints = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
        height, width = depth.shape[1:3]
        colors = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)
        valid = confidence > minConfidence
        bundle = GeometryBundle(worldPoints[valid].reshape(-1, 3), coordinateFrame="vggt-first-camera", units=Units.ARBITRARY, modelRegistry=[f"{self.spec.modelId}@{self.spec.weightsRevision}"])
        bundle.setAttribute("colors", colors[valid].reshape(-1, 3))
        # Learned multi-view estimate: not triangulated, so it is labelled MULTIVIEW_ESTIMATED with confidence from depth_conf
        bundle.fillProvenance(Provenance.MULTIVIEW_ESTIMATED)
        conf = confidence[valid]
        bundle.setAttribute("confidence", np.clip(1.0 - 1.0 / np.maximum(conf, 1.0), 0.0, 1.0))
        poses, intrinsics = {}, {}
        for index, name in enumerate(names):
            poses[name] = CameraPose(extrinsic[index, :, :3], extrinsic[index, :, 3])
            k = intrinsic[index]
            intrinsics[name] = Intrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], width, height)
        return FeedForwardResult(names, poses, intrinsics, depth[..., 0] if depth.ndim == 4 else depth, confidence, bundle, {})

    def run(self, imagePaths: list[Path], minConfidence: float = 3.0) -> FeedForwardResult:
        started = time.perf_counter()
        images = self.preprocess(imagePaths)
        raw = self.infer(images)
        result = self.postprocess(raw, images, [p.name for p in imagePaths], minConfidence)
        result.timings = {"totalSeconds": time.perf_counter() - started}
        return result

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["multi-image"], "outputs": ["camera-poses", "intrinsics", "depth", "pointmap", "confidence"], "metric": "up-to-scale", "license": self.spec.license}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None, "device": self.device}
