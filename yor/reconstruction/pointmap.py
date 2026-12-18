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


# Hidden depth that continues the background's value and slope: biharmonic interpolation of log depth from the seen pixels around each hole, with a ring of mixed edge pixels dropped
def slopeContinuousFill(depth: np.ndarray, holes: np.ndarray, valid: np.ndarray, workingSide: int = 256, ring: int = 1, net=None) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    from skimage.restoration import inpaint_biharmonic

    height, width = depth.shape
    scale = min(1.0, workingSide / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    known = cv2.resize((valid & ~holes).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    small = cv2.resize(np.where(valid & ~holes, depth, 0).astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    unknown = cv2.dilate(cv2.resize(holes.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST), np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)).astype(bool)
    known &= ~unknown
    # Pixels with no surface at all take their nearest seen depth so the solve has values everywhere; they are far from the holes that matter
    _, (iy, ix) = distance_transform_edt(~known, return_indices=True)
    logDepth = np.log(np.maximum(small[iy, ix], 1e-6))
    filled = inpaint_biharmonic(logDepth, unknown, split_into_regions=True)
    if net is not None:
        filled = learnedCorrection(net, filled, logDepth, known, unknown)
    full = np.exp(cv2.resize(filled.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR))
    return np.where(holes, full, depth)


# The learned residual runs on a crop of at least 96 px around each hole, the scale it was trained at
def learnedCorrection(net, baseLog: np.ndarray, observedLog: np.ndarray, known: np.ndarray, unknown: np.ndarray, cropSide: int = 96) -> np.ndarray:
    from yor.reconstruction.depthFillNet import learnedFill

    out = baseLog.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(unknown.astype(np.uint8))
    height, width = baseLog.shape
    for component in range(1, count):
        x, y, w, h = stats[component, :4]
        side = max(cropSide, w + 32, h + 32)
        y0 = int(np.clip(y + h // 2 - side // 2, 0, max(height - side, 0)))
        x0 = int(np.clip(x + w // 2 - side // 2, 0, max(width - side, 0)))
        crop = (slice(y0, y0 + side), slice(x0, x0 + side))
        hole = labels[crop] == component
        corrected = learnedFill(net, baseLog[crop], observedLog[crop], known[crop], hole)
        out[crop][hole] = corrected[hole]
    return out


# Per hole, keep the fill that best predicts a ring of seen background hidden from it: the closing suits planar floors and walls, the slope fill curved surfaces; the learned fill competes only when its weights are installed
def selectHiddenDepth(depth: np.ndarray, holes: np.ndarray, anchors: np.ndarray, closing: np.ndarray, net=None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    candidates = {"closing": closing, "slope": slopeContinuousFill(depth, holes, anchors)}
    if net is not None:
        candidates["learned"] = slopeContinuousFill(depth, holes, anchors, net=net)
    filled = np.where(holes, closing, depth)
    learned = np.zeros(holes.shape, bool)
    count, labels = cv2.connectedComponents(holes.astype(np.uint8))
    choices = []
    for component in range(1, count):
        hole = labels == component
        width = max(3, int(0.15 * np.sqrt(hole.sum())))
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((2 * width + 1, 2 * width + 1), np.uint8)).astype(bool) & anchors & ~hole
        if ring.sum() < 10:
            choices.append({"pixels": int(hole.sum()), "fill": "closing", "reason": "no seen ring to validate on"})
            continue
        errors = {"closing": float(np.median(np.abs(closing - depth)[ring] / depth[ring]))}
        errors["slope"] = float(np.median(np.abs(slopeContinuousFill(depth, hole | ring, anchors & ~ring) - depth)[ring] / depth[ring]))
        if net is not None:
            errors["learned"] = float(np.median(np.abs(slopeContinuousFill(depth, hole | ring, anchors & ~ring, net=net) - depth)[ring] / depth[ring]))
        pick = min(errors, key=errors.get)
        filled[hole] = candidates[pick][hole]
        learned |= hole & (pick == "learned")
        choices.append({"pixels": int(hole.sum()), "fill": pick, "ringAbsRel": errors})
    return filled, learned, choices


# Layered-depth completion: a surface at the background depth behind each occluder, labelled INTERPOLATED with low confidence
def occludedBackgroundLayer(depth: np.ndarray, mask: np.ndarray, imageRgb: np.ndarray, intrinsics: Intrinsics, template: GeometryBundle, step: int = 2, maxRelativeJump: float = 0.04, minAreaFraction: float = 0.002) -> GeometryBundle | None:
    height, width = depth.shape
    background = backgroundDepth(np.where(mask, depth, np.nan))
    occluders = occluderMask(depth, mask, background, maxRelativeJump, minAreaFraction)
    if not occluders.any():
        return None
    # Anchors exclude every near pixel, including occluder parts too small or too open to be filled
    valid = mask & np.isfinite(depth)
    near = valid & (background > np.where(valid, depth, np.inf) * (1 + maxRelativeJump))
    from yor.reconstruction.depthFillNet import loadDepthFill

    background, learned, choices = selectHiddenDepth(depth, occluders, valid & ~near, background, loadDepthFill())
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
        # Holes the learned fill won are a model's prediction, not an interpolation
        "provenance": np.where(learned[region], int(Provenance.GENERATIVE), int(Provenance.INTERPOLATED)).astype(np.uint8),
        "confidence": np.full(count, 0.1, np.float32),
        "uncertainty": (0.2 * background[region]).astype(np.float32),
    }
    return compactMesh(positions, faces, attributes, template, {"surface": "occluded background (layered depth completion)", "occluderFraction": float(occluders.mean()), "hiddenFill": choices})


def concatenateMeshes(first: GeometryBundle, second: GeometryBundle, metadata: dict) -> GeometryBundle:
    names = [n for n in first.attributes if n in second.attributes]
    attributes = {n: np.concatenate([first.attributes[n], second.attributes[n]]) for n in names}
    faces = np.concatenate([first.faces, second.faces + first.count])
    return GeometryBundle(np.concatenate([first.positions, second.positions]), faces, attributes, first.coordinateFrame, first.units, first.metricCalibrated, first.scaleSource, list(first.modelRegistry), {**first.metadata, **metadata})
