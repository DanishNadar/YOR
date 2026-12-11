from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

from yor.core.representation import GeometryBundle, Provenance, Units
from yor.models.registry import ModelSpec, modelDir, thirdPartyDir


# Zero123++ multi-view diffusion followed by the InstantMesh LRM (FlexiCubes); upstream needs CUDA and nvdiffrast
class InstantMeshAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.pipeline = None
        self.model = None
        self.device = "cuda"

    def load(self, device: str = "cuda") -> None:
        import torch
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
        from omegaconf import OmegaConf

        if not device.startswith("cuda"):
            raise RuntimeError("InstantMesh requires a CUDA device (nvdiffrast rasterisation)")
        sourcePath = str(thirdPartyDir() / "InstantMesh")
        if sourcePath not in sys.path:
            sys.path.insert(0, sourcePath)
        from src.utils.train_util import instantiate_from_config

        weights = modelDir() / self.spec.modelId
        pipeline = DiffusionPipeline.from_pretrained("sudo-ai/zero123plus-v1.2", custom_pipeline="zero123plus", torch_dtype=torch.float16)
        pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config, timestep_spacing="trailing")
        pipeline.unet.load_state_dict(torch.load(weights / "diffusion_pytorch_model.bin", map_location="cpu"), strict=True)
        self.pipeline = pipeline.to(device)
        config = OmegaConf.load(thirdPartyDir() / "InstantMesh" / "configs" / "instant-mesh-large.yaml")
        model = instantiate_from_config(config.model_config)
        stateDict = torch.load(weights / "instant_mesh_large.ckpt", map_location="cpu")["state_dict"]
        model.load_state_dict({k[14:]: v for k, v in stateDict.items() if k.startswith("lrm_generator.")}, strict=True)
        model = model.to(device)
        model.init_flexicubes_geometry(device, fovy=30.0)
        self.model = model.eval()
        self.inferConfig = config.infer_config
        self.device = device

    def preprocess(self, imageRgb: np.ndarray, removeBackground: bool = True) -> Any:
        from PIL import Image
        from src.utils.infer_util import remove_background, resize_foreground

        image = Image.fromarray(imageRgb)
        if removeBackground:
            import rembg

            image = resize_foreground(remove_background(image, rembg.new_session("u2net")), 0.85)
        return image

    def infer(self, image: Any, diffusionSteps: int = 75) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import torch
        from einops import rearrange
        from src.utils.camera_util import get_zero123plus_input_cameras
        from torchvision.transforms import v2

        multiview = self.pipeline(image, num_inference_steps=diffusionSteps).images[0]
        views = torch.from_numpy(np.asarray(multiview, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous().float()
        views = rearrange(views, "c (n h) (m w) -> (n m) c h w", n=3, m=2).unsqueeze(0).to(self.device)
        views = v2.functional.resize(views, 320, interpolation=3, antialias=True).clamp(0, 1)
        cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(self.device)
        with torch.no_grad():
            planes = self.model.forward_planes(views, cameras)
            vertices, faces, vertexColors = self.model.extract_mesh(planes, use_texture_map=False, **self.inferConfig)
        return vertices, faces, vertexColors, np.asarray(multiview)

    def postprocess(self, raw: tuple) -> GeometryBundle:
        vertices, faces, vertexColors, multiview = raw
        bundle = GeometryBundle(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64), coordinateFrame="instantmesh-object", units=Units.ARBITRARY, modelRegistry=[f"{self.spec.modelId}@{self.spec.weightsRevision}"])
        bundle.setAttribute("colors", (np.clip(np.asarray(vertexColors), 0, 1) * 255).astype(np.uint8))
        # Every surface comes from diffusion-generated views, so the whole mesh is GENERATIVE
        bundle.fillProvenance(Provenance.GENERATIVE)
        bundle.setAttribute("confidence", np.full(len(vertices), 0.2))
        bundle.metadata.update({"generatedViews": 6, "note": "geometry reconstructed from synthesised views; no surface is directly observed"})
        self.lastMultiview = multiview
        return bundle

    def run(self, imageRgb: np.ndarray, diffusionSteps: int = 75) -> GeometryBundle:
        started = time.perf_counter()
        bundle = self.postprocess(self.infer(self.preprocess(imageRgb), diffusionSteps))
        bundle.metadata["runtimeSeconds"] = time.perf_counter() - started
        return bundle

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["single-image"], "outputs": ["mesh", "vertex-colors", "generated-views"], "metric": "none", "requires": "CUDA + nvdiffrast"}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None, "device": self.device}
