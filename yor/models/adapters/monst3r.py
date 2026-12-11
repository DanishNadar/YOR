from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from yor.core.cameras import CameraPose, Intrinsics
from yor.core.representation import GeometryBundle, Provenance, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir


@dataclass
class DynamicSequence:
    names: list[str]
    poses: dict[str, CameraPose]
    intrinsics: dict[str, Intrinsics]
    frames: list[GeometryBundle]
    dynamicMasks: list[np.ndarray]
    timings: dict = field(default_factory=dict)


# MonST3R pairwise pointmaps + global alignment with temporal smoothing; follows upstream demo.py settings
class Monst3rAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.device = "cpu"

    def load(self, device: str = "cuda") -> None:
        sourcePath = str(thirdPartyDir() / "monst3r")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        from dust3r.model import AsymmetricCroCo3DStereo

        self.model = AsymmetricCroCo3DStereo.from_pretrained(str(modelDir() / self.spec.modelId)).to(device).eval()
        self.device = device

    def preprocess(self, framePaths: list[Path], imageSize: int = 512) -> list[dict]:
        from dust3r.utils.image import load_images

        return load_images([str(p) for p in framePaths], size=imageSize, verbose=False)

    def infer(self, images: list[dict], windowSize: int = 5, niter: int = 300, flowLossWeight: float = 0.01) -> Any:
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
        from dust3r.image_pairs import make_pairs
        from dust3r.inference import inference

        pairs = make_pairs(images, scene_graph=f"swinstride-{windowSize}-noncyclic", prefilter=None, symmetrize=True)
        output = inference(pairs, self.model, self.device, batch_size=16, verbose=False)
        scene = global_aligner(
            output, device=self.device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False, shared_focal=True, temporal_smoothing_weight=0.01,
            translation_weight=1.0, flow_loss_weight=flowLossWeight, flow_loss_start_epoch=0.1, flow_loss_thre=25, use_self_mask=True, num_total_iter=niter,
            empty_cache=len(images) > 72,
        )
        scene.compute_global_alignment(init="mst", niter=niter, schedule="linear", lr=0.01)
        return scene

    def postprocess(self, scene: Any, names: list[str], minConfidence: float = 1.1) -> DynamicSequence:
        from dust3r.utils.device import to_numpy

        cameraToWorld = to_numpy(scene.get_im_poses())
        focals = to_numpy(scene.get_focals()).reshape(-1)
        principal = to_numpy(scene.get_principal_points())
        points = to_numpy(scene.get_pts3d())
        confidences = to_numpy([c for c in scene.im_conf])
        masks = scene.dynamic_masks if getattr(scene, "sam2_dynamic_masks", None) is None else scene.sam2_dynamic_masks
        dynamicMasks = [to_numpy(m).astype(bool) for m in masks]
        frames, poses, intrinsics = [], {}, {}
        for index, name in enumerate(names):
            height, width = points[index].shape[:2]
            rotation = cameraToWorld[index][:3, :3].T
            poses[name] = CameraPose(rotation, -rotation @ cameraToWorld[index][:3, 3])
            intrinsics[name] = Intrinsics(focals[index], focals[index], principal[index][0], principal[index][1], width, height)
            valid = confidences[index] > minConfidence
            bundle = GeometryBundle(points[index][valid], coordinateFrame="monst3r-world", units=Units.ARBITRARY, modelRegistry=[f"{self.spec.modelId}@{self.spec.sourceRevision}"])
            colors = (np.asarray(scene.imgs[index]) * 255).astype(np.uint8)
            bundle.setAttribute("colors", colors[valid])
            bundle.fillProvenance(Provenance.MULTIVIEW_ESTIMATED)
            bundle.setAttribute("confidence", np.clip(1.0 - 1.0 / confidences[index][valid], 0.0, 1.0))
            bundle.setAttribute("dynamic", dynamicMasks[index][valid].astype(np.float32))
            bundle.metadata.update({"frame": name, "timeIndex": index})
            frames.append(bundle)
        return DynamicSequence(names, poses, intrinsics, frames, dynamicMasks)

    def run(self, framePaths: list[Path], windowSize: int = 5, niter: int = 300) -> DynamicSequence:
        started = time.perf_counter()
        images = self.preprocess(framePaths)
        scene = self.infer(images, windowSize, niter)
        result = self.postprocess(scene, [p.name for p in framePaths])
        result.timings = {"totalSeconds": time.perf_counter() - started}
        return result

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["video-frames"], "outputs": ["per-frame-pointmaps", "camera-poses", "dynamic-masks"], "metric": "up-to-scale", "license": self.spec.license}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None, "device": self.device}
