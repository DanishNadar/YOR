from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yor.anomaly.quality import toGray


@dataclass
class RegionalAnalysis:
    gridRows: int
    gridCols: int
    sharpness: np.ndarray
    exposureBad: np.ndarray
    temporalResidual: np.ndarray
    anomaly: np.ndarray
    visibility: np.ndarray


def regionGrid(height: int, width: int, rows: int, cols: int) -> list[tuple[slice, slice]]:
    ys = np.linspace(0, height, rows + 1).astype(int)
    xs = np.linspace(0, width, cols + 1).astype(int)
    return [(slice(ys[r], ys[r + 1]), slice(xs[c], xs[c + 1])) for r in range(rows) for c in range(cols)]


def workingGray(image: np.ndarray, workingWidth: int) -> np.ndarray:
    gray = toGray(image)
    scale = workingWidth / gray.shape[1]
    return cv2.resize(gray, (workingWidth, max(8, round(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA).astype(np.float32)


# Aligns `source` onto `target` with a global translation from phase correlation; returns warped image and validity mask
def alignByTranslation(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    window = cv2.createHanningWindow(target.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(target, source, window)
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    size = target.shape[::-1]
    warped = cv2.warpAffine(source, transform, size, flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpAffine(np.ones_like(source), transform, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0.5
    return warped, valid


# Region scores are relative to motion-compensated temporal neighbours, so an occluder flags only the regions it covers
def analyzeRegions(images: list[np.ndarray], masks: list[np.ndarray | None] | None = None, rows: int = 4, cols: int = 4, window: int = 2, workingWidth: int = 320) -> RegionalAnalysis:
    count = len(images)
    regionCount = rows * cols
    grays = [workingGray(image, workingWidth) for image in images]
    grid = regionGrid(*grays[0].shape, rows, cols)
    sharpness = np.zeros((count, regionCount))
    exposure = np.zeros((count, regionCount))
    temporal = np.full((count, regionCount), np.nan)
    for i, gray in enumerate(grays):
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        for r, (ys, xs) in enumerate(grid):
            patch = gray[ys, xs]
            sharpness[i, r] = laplacian[ys, xs].var()
            exposure[i, r] = np.mean((patch <= 5) | (patch >= 250))
        residuals = []
        for j in range(max(0, i - window), min(count, i + window + 1)):
            if j == i:
                continue
            warped, valid = alignByTranslation(grays[j], gray)
            residuals.append(np.where(valid, np.abs(warped - gray), np.nan))
        if residuals:
            # Median across neighbours: a region is only anomalous if it disagrees with most of them
            residualMap = np.nanmedian(np.stack(residuals), axis=0) / 255.0
            for r, (ys, xs) in enumerate(grid):
                patch = residualMap[ys, xs]
                if np.isfinite(patch).mean() > 0.3:
                    temporal[i, r] = np.nanmean(patch)
    temporal = np.where(np.isfinite(temporal), temporal, np.nanmedian(temporal) if np.isfinite(temporal).any() else 0.0)
    logSharp = np.log1p(sharpness)
    regionMedian = np.median(logSharp, axis=0, keepdims=True)
    regionMad = 1.4826 * np.median(np.abs(logSharp - regionMedian), axis=0, keepdims=True) + 0.05
    blurDeficit = np.clip((regionMedian - logSharp) / regionMad, 0, None)
    temporalMedian = np.median(temporal)
    temporalMad = 1.4826 * np.median(np.abs(temporal - temporalMedian)) + 1e-3
    temporalExcess = np.clip((temporal - temporalMedian) / temporalMad, 0, None)
    anomaly = 0.25 * blurDeficit + 0.25 * temporalExcess + 4.0 * exposure
    visibility = np.ones((count, regionCount))
    if masks is not None:
        for i, mask in enumerate(masks):
            if mask is None:
                continue
            resized = cv2.resize(mask.astype(np.uint8), (cols * 16, rows * 16), interpolation=cv2.INTER_NEAREST)
            visibility[i] = [resized[ys, xs].mean() for ys, xs in regionGrid(rows * 16, cols * 16, rows, cols)]
    return RegionalAnalysis(rows, cols, sharpness, exposure, temporal, anomaly, visibility)
