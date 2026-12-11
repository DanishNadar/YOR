from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from yor.core.cameras import umeyamaAlignment
from yor.models.registry import ModelSpec, modelDir

# Landmarks on bony structure (forehead, nose bridge, temples, cheekbones) that move least with expression
rigidLandmarkIds = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 127, 356, 234, 454, 93, 323, 116, 345, 33, 263, 133, 362]
faceOvalIds = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
regionLandmarks = {
    "noseTip": [1, 4, 5, 195], "leftEye": [33, 133, 159, 145], "rightEye": [263, 362, 386, 374],
    "lips": [0, 17, 61, 291, 13, 14], "jaw": [152, 148, 377, 172, 397], "leftEar": [234, 127], "rightEar": [454, 356],
}


@dataclass
class FaceObservation:
    landmarksPx: np.ndarray
    semanticDepth: np.ndarray
    blendshapes: dict[str, float]
    headTransform: np.ndarray | None
    faceMask: np.ndarray
    imageSize: tuple[int, int]
    notes: list[str] = field(default_factory=lambda: ["z is MediaPipe's relative depth prior (semantic), not metric depth"])


class MediaPipeFaceAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.landmarker = None

    def load(self, device: str = "cpu") -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(modelDir() / "mediapipe-face" / "face_landmarker.task")),
            output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
            running_mode=vision.RunningMode.IMAGE,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.mp = mp

    def preprocess(self, imageRgb: np.ndarray) -> Any:
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(imageRgb))

    def infer(self, prepared: Any) -> Any:
        return self.landmarker.detect(prepared)

    def postprocess(self, raw: Any, imageSize: tuple[int, int]) -> FaceObservation | None:
        if not raw.face_landmarks:
            return None
        width, height = imageSize
        landmarks = raw.face_landmarks[0]
        pixels = np.array([[p.x * width, p.y * height] for p in landmarks])
        depth = np.array([p.z * width for p in landmarks])
        blendshapes = {c.category_name: float(c.score) for c in raw.face_blendshapes[0]} if raw.face_blendshapes else {}
        transform = np.asarray(raw.facial_transformation_matrixes[0]) if raw.facial_transformation_matrixes else None
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [pixels[faceOvalIds].round().astype(np.int32)], 1)
        return FaceObservation(pixels, depth, blendshapes, transform, mask.astype(bool), imageSize)

    def run(self, imageRgb: np.ndarray) -> FaceObservation | None:
        return self.postprocess(self.infer(self.preprocess(imageRgb)), (imageRgb.shape[1], imageRgb.shape[0]))

    def capabilities(self) -> dict[str, Any]:
        return {"inputs": ["image"], "outputs": ["478-landmarks", "blendshapes", "head-pose", "face-mask"], "metric": False}

    def healthcheck(self) -> dict[str, Any]:
        return {"loaded": self.landmarker is not None}


# F_j(t) = R_t F_j(0) + T_t + δ_j(t): rigid head motion from stable landmarks, δ is the non-rigid (expression) residual
def decomposeFacialMotion(reference: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale, rotation, translation = umeyamaAlignment(reference[rigidLandmarkIds], current[rigidLandmarkIds], withScale=True)
    predicted = scale * reference @ rotation.T + translation
    return rotation, translation, current - predicted


def expressionChange(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    _, _, residual = decomposeFacialMotion(reference, current)
    span = np.linalg.norm(reference[rigidLandmarkIds].max(0) - reference[rigidLandmarkIds].min(0))
    magnitude = np.linalg.norm(residual, axis=1) / max(span, 1e-9)
    return {region: float(magnitude[ids].mean()) for region, ids in regionLandmarks.items()} | {"overall": float(magnitude.mean())}
