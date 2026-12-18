from __future__ import annotations

from typing import Any

import numpy as np

from yor.models.registry import ModelSpec, modelDir

# CelebAMask-HQ classes as the checkpoint's config lists them
labels = ["background", "skin", "nose", "eye_g", "l_eye", "r_eye", "l_brow", "r_brow", "l_ear", "r_ear", "mouth", "u_lip", "l_lip", "hair", "hat", "ear_r", "neck_l", "neck", "cloth"]


class FaceParsingAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.processor = None

    def load(self, device: str = "cpu") -> None:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        path = str(modelDir() / self.spec.modelId)
        self.processor = SegformerImageProcessor.from_pretrained(path)
        self.model = SegformerForSemanticSegmentation.from_pretrained(path).to(device).eval()
        self.device = device
        if [self.model.config.id2label[i] for i in range(len(labels))] != labels:
            raise RuntimeError(f"face-parsing labels differ from the expected CelebAMask-HQ list: {self.model.config.id2label}")

    def preprocess(self, imageRgb: np.ndarray) -> Any:
        return self.processor(images=imageRgb, return_tensors="pt")["pixel_values"].to(self.device)

    def infer(self, prepared: Any) -> Any:
        import torch

        with torch.no_grad():
            return self.model(pixel_values=prepared).logits

    def postprocess(self, logits: Any, size: tuple[int, int]) -> np.ndarray:
        import torch

        upsampled = torch.nn.functional.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return upsampled.softmax(1)[0].cpu().numpy()

    # Per-class probabilities (classes x H x W) for a face crop; callers crop to the face first, as the model expects
    def run(self, imageRgb: np.ndarray) -> np.ndarray:
        return self.postprocess(self.infer(self.preprocess(imageRgb)), imageRgb.shape[:2])

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["face-crop"], "outputs": ["class-probabilities"], "classes": labels}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.model is not None}
