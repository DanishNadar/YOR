from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class ImageQuality:
    sharpness: float
    tenengrad: float
    brightness: float
    contrast: float
    underexposed: float
    overexposed: float
    blockiness: float
    noise: float

    def toVector(self) -> np.ndarray:
        return np.array([np.log1p(self.sharpness), np.log1p(self.tenengrad), self.brightness, self.contrast, self.underexposed, self.overexposed, self.blockiness, self.noise], dtype=np.float64)

    def asDict(self) -> dict[str, float]:
        return asdict(self)


qualityFeatureNames = ["logSharpness", "logTenengrad", "brightness", "contrast", "underexposed", "overexposed", "blockiness", "noise"]


def toGray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Measures on a fixed working width so scores are comparable across resolutions
def measureQuality(image: np.ndarray, workingWidth: int = 640) -> ImageQuality:
    gray = toGray(image)
    if gray.shape[1] > workingWidth:
        scale = workingWidth / gray.shape[1]
        gray = cv2.resize(gray, (workingWidth, max(1, round(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    grayFloat = gray.astype(np.float32)
    laplacian = cv2.Laplacian(grayFloat, cv2.CV_32F)
    gradX = cv2.Sobel(grayFloat, cv2.CV_32F, 1, 0)
    gradY = cv2.Sobel(grayFloat, cv2.CV_32F, 0, 1)
    return ImageQuality(
        sharpness=float(laplacian.var()),
        tenengrad=float(np.mean(gradX**2 + gradY**2)),
        brightness=float(grayFloat.mean() / 255.0),
        contrast=float(grayFloat.std() / 255.0),
        underexposed=float(np.mean(gray <= 5)),
        overexposed=float(np.mean(gray >= 250)),
        blockiness=measureBlockiness(grayFloat),
        noise=estimateNoise(grayFloat),
    )


# Ratio of gradient energy on 8-pixel block boundaries vs elsewhere; ~1 for clean images, larger for JPEG/H.264 blocking
def measureBlockiness(gray: np.ndarray) -> float:
    horizontalDiff = np.abs(np.diff(gray, axis=1))
    columns = np.arange(horizontalDiff.shape[1])
    boundary = horizontalDiff[:, columns % 8 == 7].mean() if horizontalDiff.shape[1] >= 8 else 0.0
    interior = horizontalDiff[:, columns % 8 != 7].mean() + 1e-6
    return float(boundary / interior)


# Immerkaer fast noise sigma estimate
def estimateNoise(gray: np.ndarray) -> float:
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(gray, cv2.CV_32F, kernel)
    height, width = gray.shape
    return float(np.sqrt(np.pi / 2) * np.abs(response[1:-1, 1:-1]).sum() / (6 * max(1, (width - 2) * (height - 2))))


def perceptualHash(image: np.ndarray, hashSize: int = 8) -> np.ndarray:
    gray = cv2.resize(toGray(image), (hashSize * 4, hashSize * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(gray)[:hashSize, :hashSize]
    return (dct > np.median(dct)).flatten()


def hammingDistance(hashA: np.ndarray, hashB: np.ndarray) -> int:
    return int(np.count_nonzero(hashA != hashB))


# Thumbnail used for cheap motion/novelty during streaming decode
def motionThumbnail(image: np.ndarray, width: int = 160) -> np.ndarray:
    gray = toGray(image)
    height = max(1, round(gray.shape[0] * width / gray.shape[1]))
    return cv2.GaussianBlur(cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)


def thumbnailChange(thumbA: np.ndarray, thumbB: np.ndarray) -> float:
    return float(np.mean(np.abs(thumbA - thumbB)) / 255.0)
