from __future__ import annotations

import importlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

repoRoot = Path(__file__).resolve().parents[2]


def modelDir() -> Path:
    return Path(os.environ.get("YOR_MODEL_DIR", repoRoot / ".models"))


def thirdPartyDir() -> Path:
    return Path(os.environ.get("YOR_THIRD_PARTY_DIR", repoRoot / "third_party"))


@dataclass
class ModelSpec:
    modelId: str
    task: str
    adapter: str
    sourceRepo: str
    sourceRevision: str
    weightsRepo: str | None
    weightsRevision: str | None
    weightsFiles: list[str]
    license: str
    commercialUse: bool
    sizeGb: float
    requiresCuda: bool
    minRamGb: float
    minVramGb: float = 0.0
    paper: str | None = None
    notes: str = ""
    extraUrls: dict[str, str] = field(default_factory=dict)


# Revisions are the commits verified on 2026-12-09; bump deliberately and re-run model smoke tests
modelSpecs: dict[str, ModelSpec] = {
    spec.modelId: spec for spec in [
        ModelSpec("triposr", "image-to-mesh", "yor.models.adapters.triposr:TripoSrAdapter", "https://github.com/VAST-AI-Research/TripoSR", "107cefdc244c39106fa830359024f6a2f1c78871",
                  "stabilityai/TripoSR", "5b521936b01fbe1890f6f9baed0254ab6351c04a", ["config.yaml", "model.ckpt"], "MIT", True, 1.68, False, 8.0, 6.0, "arXiv:2403.02151",
                  "CPU inference supported (slow); YOR replaces the torchmcubes extension with PyMCubes so no compiler is needed."),
        ModelSpec("triposg", "image-to-mesh", "yor.models.adapters.triposg:TripoSgAdapter", "https://github.com/VAST-AI-Research/TripoSG", "fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c",
                  "VAST-AI/TripoSG", "2c1c516d22d58db486a058d98d31bb6177344e06",
                  ["model_index.json", "scheduler/scheduler_config.json", "feature_extractor_dinov2/preprocessor_config.json", "image_encoder_dinov2/config.json", "image_encoder_dinov2/model.safetensors",
                   "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"],
                  "MIT", True, 7.9, False, 24.0, 8.0, "arXiv:2502.06608",
                  "1.5B rectified-flow DiT over an SDF VAE; full 360-degree shape prior. CPU via float32 and skimage marching cubes (diso stubbed); slow without CUDA."),
        ModelSpec("moge2-vits", "monocular-geometry", "yor.models.adapters.moge:MoGeAdapter", "https://github.com/microsoft/MoGe", "74fbce054ebed49800de42d0ad0e83495065719a",
                  "Ruicheng/moge-2-vits-normal", "26b477f41595707c5db6770294c0d1721e8ed4ed", ["model.pt"], "MIT", True, 0.14, False, 4.0, 2.0, "MoGe-2 (Wang et al.)", "Small variant, fast on CPU; metric-scale output."),
        ModelSpec("moge2-vitl", "monocular-geometry", "yor.models.adapters.moge:MoGeAdapter", "https://github.com/microsoft/MoGe", "74fbce054ebed49800de42d0ad0e83495065719a",
                  "Ruicheng/moge-2-vitl-normal", "cb0e8bbd6b1e243589717c78e750b1ba4c093acf", ["model.pt"], "MIT", True, 1.32, False, 8.0, 6.0, "MoGe-2 (Wang et al.)", "Large variant; best quality."),
        ModelSpec("mediapipe-face", "face-landmarks", "yor.models.adapters.mediapipeFace:MediaPipeFaceAdapter", "https://github.com/google-ai-edge/mediapipe", "pip:mediapipe",
                  None, None, ["face_landmarker.task"], "Apache-2.0", True, 0.004, False, 1.0, 0.0, None, "478 landmarks; z is a relative semantic prior, not metric depth.",
                  {"face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"}),
        ModelSpec("face-parsing", "face-segmentation", "yor.models.adapters.faceParsing:FaceParsingAdapter", "https://github.com/NVlabs/SegFormer", "pip:transformers",
                  "jonathandinu/face-parsing", "a99b26503a09c8cc0de4aad7057d39ac9224979e", ["config.json", "preprocessor_config.json", "model.safetensors"],
                  "Non-commercial research and educational use (SegFormer code / CelebAMask-HQ data terms)", False, 0.34, False, 2.0, 0.0, "arXiv:2105.15203",
                  "SegFormer-B5 fine-tuned on CelebAMask-HQ: 19 face classes incl. eyeglasses, hair, ears. Runs locally; images never leave the machine."),
        ModelSpec("colmap", "structure-from-motion", "yor.models.adapters.classical:ColmapAdapter", "https://github.com/colmap/colmap", "pip:pycolmap",
                  None, None, [], "BSD-3-Clause", True, 0.0, False, 4.0, 0.0, None, "Sparse SfM on CPU; PatchMatch dense stereo requires a CUDA build."),
        ModelSpec("openmvs", "multi-view-stereo", "yor.models.adapters.classical:OpenMvsAdapter", "https://github.com/cdcseacave/openMVS", "binary",
                  None, None, [], "AGPL-3.0", True, 0.0, False, 8.0, 0.0, None, "External binaries; AGPL obligations apply if distributed or served."),
        ModelSpec("vggt", "feed-forward-multiview", "yor.models.adapters.vggt:VggtAdapter", "https://github.com/facebookresearch/vggt", "a288dd0f14786c93483e45524328726ab7b1b4ce",
                  "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9", ["model.pt"], "CC-BY-NC-4.0 weights / VGGT License code", False, 5.0, False, 16.0, 12.0, "arXiv:2503.11651",
                  "Non-commercial weights; disabled unless YOR_ALLOW_NONCOMMERCIAL=1."),
        ModelSpec("monst3r", "dynamic-reconstruction", "yor.models.adapters.monst3r:Monst3rAdapter", "https://github.com/Junyi42/monst3r", "574cc77ad278bad582f470e5382624e01f8769a7",
                  "Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt", None, ["model.safetensors"], "CC-BY-NC-SA-4.0", False, 2.3, True, 16.0, 16.0, "arXiv:2410.03825",
                  "Requires CUDA for practical runtimes; non-commercial."),
        ModelSpec("instantmesh", "image-to-mesh", "yor.models.adapters.instantmesh:InstantMeshAdapter", "https://github.com/TencentARC/InstantMesh", "08822c52fdc399b93ea00e4fa9e596344ed52ccc",
                  "TencentARC/InstantMesh", "b785b4ecfb6636ef34a08c748f96f6a5686244d0", ["instant_mesh_large.ckpt", "diffusion_pytorch_model.bin"], "Apache-2.0 (nvdiffrast: NVIDIA Source Code License, non-commercial)", False, 7.27, True, 24.0, 16.0, None,
                  "Needs CUDA + nvdiffrast; runs Zero123++ multi-view diffusion (generative views)."),
    ]
}


class ModelAdapter(Protocol):
    spec: ModelSpec

    def load(self, device: str = "cpu") -> None: ...

    def preprocess(self, inputs: Any) -> Any: ...

    def infer(self, prepared: Any) -> Any: ...

    def postprocess(self, raw: Any) -> Any: ...

    def capabilities(self) -> dict[str, Any]: ...

    def healthcheck(self) -> dict[str, Any]: ...


# Set on an API that runs no models itself: the capabilities probed inside its worker (scripts/build_worker_snapshot.py)
def workerCapabilities() -> dict[str, Any] | None:
    raw = os.environ.get("YOR_WORKERCAPABILITIES")
    return json.loads(raw) if raw else None


def cudaAvailable() -> bool:
    capabilities = workerCapabilities()
    if capabilities is not None:
        return bool(capabilities.get("cuda"))
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def weightsPresent(spec: ModelSpec) -> bool:
    if spec.modelId == "colmap":
        return importlib.util.find_spec("pycolmap") is not None
    if spec.modelId == "openmvs":
        return shutil.which("DensifyPointCloud") is not None
    return all((modelDir() / spec.modelId / f).exists() for f in spec.weightsFiles)


def sourcePresent(spec: ModelSpec) -> bool:
    if spec.sourceRevision.startswith(("pip:", "binary")):
        return True
    return (thirdPartyDir() / spec.sourceRepo.rstrip("/").split("/")[-1]).exists()


# Availability drives UI: a mode is offered only if every model it needs reports available
def availability(spec: ModelSpec) -> dict[str, Any]:
    capabilities = workerCapabilities()
    if capabilities is not None:
        probed = capabilities.get("models", {}).get(spec.modelId, {"available": False, "blockedReasons": ["not probed in the worker snapshot"]})
        return {**asdict(spec), "available": probed["available"], "blockedReasons": probed["blockedReasons"]}
    reasons = []
    if spec.requiresCuda and not cudaAvailable():
        reasons.append("requires an NVIDIA CUDA GPU")
    if not spec.commercialUse and os.environ.get("YOR_ALLOW_NONCOMMERCIAL") != "1":
        reasons.append(f"non-commercial license ({spec.license}); set YOR_ALLOW_NONCOMMERCIAL=1 to enable for research")
    if not sourcePresent(spec):
        reasons.append("upstream source not installed (scripts/install_models.py)")
    if not weightsPresent(spec):
        reasons.append("weights not installed (scripts/install_models.py)")
    return {**asdict(spec), "available": not reasons, "blockedReasons": reasons}


def loadAdapter(modelId: str):
    spec = modelSpecs[modelId]
    moduleName, className = spec.adapter.split(":")
    return getattr(importlib.import_module(moduleName), className)(spec)


_loadedAdapters: dict[str, Any] = {}


# Lazy load with process-level cache so workers keep weights resident between jobs
def getAdapter(modelId: str, device: str = "cpu"):
    key = f"{modelId}@{device}"
    if key not in _loadedAdapters:
        adapter = loadAdapter(modelId)
        adapter.load(device)
        _loadedAdapters[key] = adapter
    return _loadedAdapters[key]
