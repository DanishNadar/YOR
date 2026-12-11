from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from yor.core.cameras import Intrinsics
from yor.core.representation import GeometryBundle, Provenance, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir


@dataclass
class SceneGeometry:
    points: GeometryBundle
    depth: np.ndarray
    mask: np.ndarray
    normals: np.ndarray | None
    intrinsics: Intrinsics
    metricScale: bool
    timings: dict


class MoGeAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.device = "cpu"

    def load(self, device: str = "cpu") -> None:
        sourcePath = str(thirdPartyDir() / "MoGe")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        from moge.model.v2 import MoGeModel

        self.model = MoGeModel.from_pretrained(str(modelDir() / self.spec.modelId / "model.pt")).to(device).eval()
        self.device = device

    def preprocess(self, imageRgb: np.ndarray, maxSide: int = 1024) -> tuple[Any, float]:
        import cv2
        import torch

        scale = min(1.0, maxSide / max(imageRgb.shape[:2]))
        if scale < 1.0:
            imageRgb = cv2.resize(imageRgb, (round(imageRgb.shape[1] * scale), round(imageRgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(imageRgb.astype(np.float32) / 255.0).permute(2, 0, 1).to(self.device), scale

    def infer(self, tensor: Any, resolutionLevel: int = 9, fovX: float | None = None) -> dict:
        import torch

        with torch.no_grad():
            return self.model.infer(tensor, resolution_level=resolutionLevel, fov_x=fovX, use_fp16=self.device != "cpu")

    def postprocess(self, output: dict, imageRgb: np.ndarray) -> SceneGeometry:
        points = output["points"].cpu().numpy()
        depth = output["depth"].cpu().numpy()
        mask = output["mask"].cpu().numpy().astype(bool) if output.get("mask") is not None else np.isfinite(depth)
        normals = output["normal"].cpu().numpy() if output.get("normal") is not None else None
        height, width = depth.shape
        normalizedK = output["intrinsics"].cpu().numpy()
        intrinsics = Intrinsics(normalizedK[0, 0] * width, normalizedK[1, 1] * height, normalizedK[0, 2] * width, normalizedK[1, 2] * height, width, height)
        valid = mask & np.isfinite(depth)
        import cv2

        colors = cv2.resize(imageRgb, (width, height), interpolation=cv2.INTER_AREA)[valid]
        # MoGe camera frame: x right, y down, z forward (OpenCV)
        bundle = GeometryBundle(points[valid], coordinateFrame="camera-opencv", units=Units.METER if self.spec.modelId.startswith("moge2") else Units.ARBITRARY, modelRegistry=[f"{self.spec.modelId}@{self.spec.weightsRevision}"])
        bundle.setAttribute("colors", colors)
        bundle.fillProvenance(Provenance.MONOCULAR_ESTIMATED)
        if normals is not None:
            bundle.setAttribute("normals", normals[valid])
        # Relative uncertainty grows with depth for monocular estimates; heuristic, not calibrated
        bundle.setAttribute("uncertainty", 0.05 * depth[valid])
        bundle.setAttribute("confidence", np.full(valid.sum(), 0.5))
        bundle.metricCalibrated = False
        bundle.scaleSource = "moge2-predicted-metric-scale (estimated, not calibrated)"
        bundle.metadata.update({"occludedGeometry": "absent: monocular estimate contains only visible surfaces", "imageSize": [width, height]})
        return SceneGeometry(bundle, np.where(valid, depth, np.nan), valid, normals, intrinsics, True, {})

    def run(self, imageRgb: np.ndarray, resolutionLevel: int = 9, maxSide: int = 1024) -> SceneGeometry:
        started = time.perf_counter()
        tensor, _ = self.preprocess(imageRgb, maxSide)
        output = self.infer(tensor, resolutionLevel)
        inferSeconds = time.perf_counter() - started
        result = self.postprocess(output, imageRgb)
        result.timings = {"inferenceSeconds": inferSeconds, "totalSeconds": time.perf_counter() - started}
        return result

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["single-image"], "outputs": ["depth", "pointmap", "normals", "intrinsics", "mask"], "metric": "estimated"}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None, "device": self.device}
