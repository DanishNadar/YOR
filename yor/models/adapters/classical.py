from __future__ import annotations

from pathlib import Path
from typing import Any

from yor.models.registry import ModelSpec
from yor.reconstruction.dense import openMvsAvailable, runOpenMvs
from yor.reconstruction.sfm import SfmConfig, SfmResult, runSfm


# Registry adapter for pycolmap incremental SfM (CPU); dense stereo is handled by yor.reconstruction.dense
class ColmapAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.device = "cpu"

    def load(self, device: str = "cpu") -> None:
        import pycolmap

        self.version = pycolmap.__version__
        self.hasCuda = bool(getattr(pycolmap, "has_cuda", False))
        self.device = device

    def preprocess(self, inputs: dict) -> dict:
        return {"imageDir": Path(inputs["imageDir"]), "workDir": Path(inputs["workDir"]), "imageNames": inputs.get("imageNames"), "ordered": inputs.get("ordered", False), "config": inputs.get("config") or SfmConfig()}

    def infer(self, prepared: dict) -> SfmResult:
        return runSfm(prepared["imageDir"], prepared["workDir"], prepared["config"], prepared["imageNames"], prepared["ordered"])

    def postprocess(self, raw: SfmResult) -> SfmResult:
        return raw

    def run(self, imageDir: Path, workDir: Path, config: SfmConfig | None = None, imageNames: list[str] | None = None, ordered: bool = False) -> SfmResult:
        return self.postprocess(self.infer(self.preprocess({"imageDir": imageDir, "workDir": workDir, "config": config, "imageNames": imageNames, "ordered": ordered})))

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["multi-image"], "outputs": ["camera-poses", "intrinsics", "sparse-points"], "metric": "up-to-scale", "denseStereo": "requires CUDA build" if not getattr(self, "hasCuda", False) else "available"}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": hasattr(self, "version"), "version": getattr(self, "version", None), "cuda": getattr(self, "hasCuda", False)}


# Wraps the OpenMVS command-line pipeline; available only when its binaries are on PATH
class OpenMvsAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def load(self, device: str = "cpu") -> None:
        if not openMvsAvailable():
            raise FileNotFoundError("OpenMVS binaries (InterfaceCOLMAP, DensifyPointCloud, ReconstructMesh) are not on PATH")

    def preprocess(self, inputs: dict) -> dict:
        return {"undistortedDir": Path(inputs["undistortedDir"]), "workDir": Path(inputs["workDir"]), "texture": inputs.get("texture", True)}

    def infer(self, prepared: dict) -> Path:
        return runOpenMvs(prepared["undistortedDir"], prepared["workDir"], prepared["texture"])

    def postprocess(self, raw: Path) -> Path:
        return raw

    def run(self, undistortedDir: Path, workDir: Path, texture: bool = True) -> Path:
        return self.postprocess(self.infer(self.preprocess({"undistortedDir": undistortedDir, "workDir": workDir, "texture": texture})))

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["colmap-undistorted-workspace"], "outputs": ["dense-points", "mesh", "texture"], "metric": "up-to-scale"}

    def healthcheck(self) -> dict[str, Any]:
        return {"binaries": openMvsAvailable()}
