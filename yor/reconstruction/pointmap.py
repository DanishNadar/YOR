from __future__ import annotations

import warnings

import cv2
import numpy as np

from yor.core.cameras import Intrinsics
from yor.core.representation import GeometryBundle, Provenance


# Two triangles per grid cell whose four corners exist and whose depths differ by less than the relative jump
def gridFaces(indexMap: np.ndarray, depth: np.ndarray, step: int, maxRelativeJump: float) -> np.ndarray:
    sub = indexMap[::step, ::step]
    subDepth = depth[::step, ::step]
    a, b, c, d = sub[:-1, :-1], sub[:-1, 1:], sub[1:, :-1], sub[1:, 1:]
    stack = np.stack([subDepth[:-1, :-1], subDepth[:-1, 1:], subDepth[1:, :-1], subDepth[1:, 1:]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spread = (np.nanmax(stack, 0) - np.nanmin(stack, 0)) / np.nanmin(stack, 0)
    valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0) & (spread < maxRelativeJump)
    return np.concatenate([np.stack([a[valid], c[valid], b[valid]], 1), np.stack([b[valid], c[valid], d[valid]], 1)])


def compactMesh(positions: np.ndarray, faces: np.ndarray, attributes: dict[str, np.ndarray], template: GeometryBundle, metadata: dict) -> GeometryBundle:
    used = np.unique(faces)
    remap = -np.ones(len(positions), np.int64)
    remap[used] = np.arange(len(used))
    return GeometryBundle(positions[used], remap[faces], {k: v[used] for k, v in attributes.items()}, template.coordinateFrame, template.units, template.metricCalibrated, template.scaleSource, list(template.modelRegistry), {**template.metadata, **metadata})


# Triangulates the pixel grid, dropping triangles across depth discontinuities; deliberately not watertight
def gridMeshFromPointMap(depth: np.ndarray, points: GeometryBundle, mask: np.ndarray, step: int = 2, maxRelativeJump: float = 0.04) -> GeometryBundle:
    indexMap = -np.ones(depth.shape, np.int64)
    indexMap[mask] = np.arange(mask.sum())
    faces = gridFaces(indexMap, np.where(mask, depth, np.nan), step, maxRelativeJump)
    return compactMesh(points.positions, faces, points.attributes, points, {"surface": "pointmap grid, discontinuities removed"})


# Far-side depth under near occluders: grey closing fills depth valleys narrower than the kernel and leaves monotone ramps (floors, walls) unchanged
def backgroundDepth(depth: np.ndarray, kernelFraction: float = 0.6, workingSide: int = 256) -> np.ndarray:
    height, width = depth.shape
    filled = np.where(np.isfinite(depth), depth, np.nanmax(depth)).astype(np.float32)
    scale = workingSide / max(height, width)
    small = cv2.resize(filled, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    size = int(kernelFraction * max(small.shape)) | 1
    padded = cv2.copyMakeBorder(small, size, size, size, size, cv2.BORDER_REPLICATE)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))[size:-size, size:-size]
    return cv2.resize(closed, (width, height), interpolation=cv2.INTER_LINEAR)


# Occluders are near regions bounded by a real depth discontinuity, so a smooth bulge toward the camera is never treated as hiding anything
def occluderMask(depth: np.ndarray, mask: np.ndarray, background: np.ndarray, maxRelativeJump: float, minAreaFraction: float) -> np.ndarray:
    valid = mask & np.isfinite(depth)
    logDepth = np.log(np.where(valid, depth, 1.0))
    # Only jumps between two valid pixels count; an object against masked sky hides nothing we could interpolate
    horizontal = (np.abs(np.diff(logDepth, axis=1)) > np.log1p(maxRelativeJump)) & valid[:, 1:] & valid[:, :-1]
    vertical = (np.abs(np.diff(logDepth, axis=0)) > np.log1p(maxRelativeJump)) & valid[1:] & valid[:-1]
    edges = np.zeros_like(valid)
    edges[:, 1:] |= horizontal
    edges[1:] |= vertical
    candidate = valid & (background > np.where(valid, depth, np.inf) * (1 + maxRelativeJump))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    nearEdge = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    keep = np.zeros(count, bool)
    keep[np.unique(labels[candidate & nearEdge])] = True
    keep &= stats[:, cv2.CC_STAT_AREA] >= minAreaFraction * depth.size
    keep[0] = False
    occluders = keep[labels]
    # Interpolate, never extrapolate: a hidden pixel needs observed background on both sides along its row or its column
    seen = valid & ~occluders

    def between(axis: int) -> np.ndarray:
        before = np.maximum.accumulate(seen, axis=axis)
        after = np.flip(np.maximum.accumulate(np.flip(seen, axis=axis), axis=axis), axis=axis)
        return before & after
    return occluders & (between(0) | between(1))


# Layered-depth completion: a surface at the background depth behind each occluder, labelled INTERPOLATED with low confidence
def occludedBackgroundLayer(depth: np.ndarray, mask: np.ndarray, imageRgb: np.ndarray, intrinsics: Intrinsics, template: GeometryBundle, step: int = 2, maxRelativeJump: float = 0.04, minAreaFraction: float = 0.002) -> GeometryBundle | None:
    height, width = depth.shape
    background = backgroundDepth(np.where(mask, depth, np.nan))
    occluders = occluderMask(depth, mask, background, maxRelativeJump, minAreaFraction)
    if not occluders.any():
        return None
    # A ring of visible background around each occluder overlaps the visible mesh so the layer meets it without a gap
    region = cv2.dilate(occluders.astype(np.uint8), np.ones((4 * step + 1, 4 * step + 1), np.uint8)).astype(bool) & mask
    v, u = np.mgrid[0:height, 0:width]
    rays = np.stack([(u + 0.5 - intrinsics.cx) / intrinsics.fx, (v + 0.5 - intrinsics.cy) / intrinsics.fy, np.ones((height, width))], axis=-1)
    positions = (rays * background[..., None])[region].astype(np.float32)
    indexMap = -np.ones((height, width), np.int64)
    indexMap[region] = np.arange(region.sum())
    faces = gridFaces(indexMap, np.where(region, background, np.nan), step, maxRelativeJump)
    if not len(faces):
        return None
    colorImage = cv2.resize(imageRgb, (width, height), interpolation=cv2.INTER_AREA)
    half = (max(1, width // 2), max(1, height // 2))
    holes = cv2.resize(occluders.astype(np.uint8), half, interpolation=cv2.INTER_NEAREST)
    inpainted = cv2.resize(cv2.inpaint(cv2.resize(colorImage, half, interpolation=cv2.INTER_AREA), holes, 5, cv2.INPAINT_TELEA), (width, height), interpolation=cv2.INTER_LINEAR)
    colors = np.where(occluders[..., None], inpainted, colorImage)[region]
    count = len(positions)
    attributes = {
        "colors": colors.astype(np.uint8),
        "provenance": np.full(count, int(Provenance.INTERPOLATED), np.uint8),
        "confidence": np.full(count, 0.1, np.float32),
        "uncertainty": (0.2 * background[region]).astype(np.float32),
    }
    return compactMesh(positions, faces, attributes, template, {"surface": "occluded background (layered depth completion)", "occluderFraction": float(occluders.mean())})


def concatenateMeshes(first: GeometryBundle, second: GeometryBundle, metadata: dict) -> GeometryBundle:
    names = [n for n in first.attributes if n in second.attributes]
    attributes = {n: np.concatenate([first.attributes[n], second.attributes[n]]) for n in names}
    faces = np.concatenate([first.faces, second.faces + first.count])
    return GeometryBundle(np.concatenate([first.positions, second.positions]), faces, attributes, first.coordinateFrame, first.units, first.metricCalibrated, first.scaleSource, list(first.modelRegistry), {**first.metadata, **metadata})
