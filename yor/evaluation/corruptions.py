from __future__ import annotations

import cv2
import numpy as np

from yor.core.cameras import CameraPose


def motionBlur(image: np.ndarray, length: int = 15, angleDeg: float = 0.0) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angleDeg, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    return cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))


def defocusBlur(image: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def exposureShift(image: np.ndarray, stops: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * (2.0**stops), 0, 255).astype(np.uint8)


def jpegCompression(image: np.ndarray, quality: int = 8) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)


# Random rectangular occluder covering `fraction` of the image; returns the occlusion mask too
def occlusion(image: np.ndarray, fraction: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    side = np.sqrt(fraction)
    h, w = int(height * side), int(width * side)
    y, x = rng.integers(0, height - h + 1), rng.integers(0, width - w + 1)
    result = image.copy()
    result[y:y + h, x:x + w] = rng.integers(0, 255, size=(1, 1, image.shape[2]) if image.ndim == 3 else 1)
    mask = np.zeros((height, width), bool)
    mask[y:y + h, x:x + w] = True
    return result, mask


def dropFrames(count: int, fraction: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, int(round(count * (1 - fraction))), replace=False))


def perturbPose(pose: CameraPose, rotationDeg: float, translationSigma: float, seed: int = 0) -> CameraPose:
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    delta, _ = cv2.Rodrigues(axis * np.deg2rad(rotationDeg))
    return CameraPose(delta @ pose.rotation, pose.translation + rng.normal(scale=translationSigma, size=3))


corruptionRegistry = {
    "motionBlur": lambda image, severity, seed: motionBlur(image, int(5 + 10 * severity), 30.0 * seed),
    "defocusBlur": lambda image, severity, seed: defocusBlur(image, 1.0 + 4.0 * severity),
    "underexposure": lambda image, severity, seed: exposureShift(image, -1.5 * severity - 1.0),
    "overexposure": lambda image, severity, seed: exposureShift(image, 1.0 + 1.5 * severity),
    "compression": lambda image, severity, seed: jpegCompression(image, max(2, int(30 - 25 * severity))),
    "occlusion": lambda image, severity, seed: occlusion(image, 0.1 + 0.3 * severity, seed)[0],
}
