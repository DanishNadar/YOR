# Hidden-surface fill benchmark: random near occluders pasted over ray-cast ground-truth depth, each fill scored on the hidden pixels
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from scipy.ndimage import distance_transform_edt
from skimage.restoration import inpaint_biharmonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yor.evaluation.views import lookAt
from yor.reconstruction.depthFillNet import loadDepthFill
from yor.reconstruction.pointmap import backgroundDepth, selectHiddenDepth, slopeContinuousFill

side = 256
root = Path(__file__).resolve().parents[1] / "data" / "single-view-gt"


def renderDepth(name):
    camera = json.loads((root / name / "camera.json").read_text())
    mesh = trimesh.load(root / name / "reference.ply", process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    eye, target, up = (np.array(camera[k], float) for k in ("eye", "target", "up"))
    right, cameraUp, forward = lookAt(eye, target, up)
    focal = (side / 2) / np.tan(np.radians(camera["fovyDegrees"]) / 2)
    grid = (np.arange(side) + 0.5 - side / 2) / focal
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * cameraUp
    norms = np.linalg.norm(directions, axis=-1)
    hits = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(eye, directions.shape), directions / norms[..., None]], -1).astype(np.float32)))
    t = hits["t_hit"].numpy()
    depth = np.where(np.isfinite(t), t / norms, np.nan)
    return depth, focal


# Augmentation: random near occluders (discs, thin bars like glasses rims, blobs) pasted over the surface
def randomOccluders(mask, rng, count=6):
    occ = np.zeros(mask.shape, np.uint8)
    ys, xs = np.nonzero(mask)
    for _ in range(count):
        i = rng.integers(len(ys))
        cy, cx = int(ys[i]), int(xs[i])
        kind = rng.integers(3)
        if kind == 0:
            cv2.circle(occ, (cx, cy), int(rng.integers(4, 16)), 1, -1)
        elif kind == 1:
            angle = rng.uniform(0, np.pi)
            length = rng.integers(15, 50)
            d = np.array([np.cos(angle), np.sin(angle)]) * length / 2
            cv2.line(occ, (int(cx - d[0]), int(cy - d[1])), (int(cx + d[0]), int(cy + d[1])), 1, int(rng.integers(2, 6)))
        else:
            cv2.ellipse(occ, (cx, cy), (int(rng.integers(6, 20)), int(rng.integers(3, 10))), rng.uniform(0, 180), 0, 360, 1, -1)
    return occ.astype(bool)


def bothSides(seen):
    def between(axis):
        before = np.maximum.accumulate(seen, axis=axis)
        after = np.flip(np.maximum.accumulate(np.flip(seen, axis=axis), axis=axis), axis=axis)
        return before & after
    return between(0) & between(1)


def fillClosing(depth, occluded):
    return backgroundDepth(depth)


def fillBiharmonic(depth, occluded, ring=1):
    known = np.isfinite(depth) & ~occluded
    unknown = cv2.dilate(occluded.astype(np.uint8), np.ones((2 * ring + 1,) * 2, np.uint8)).astype(bool)
    _, (iy, ix) = distance_transform_edt(~known, return_indices=True)
    logDepth = np.log(depth[iy, ix])
    out = logDepth.copy()
    # Solve only near each hole for speed
    ys, xs = np.nonzero(unknown)
    pad = 12
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, depth.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, depth.shape[1])
    out[y0:y1, x0:x1] = inpaint_biharmonic(logDepth[y0:y1, x0:x1], unknown[y0:y1, x0:x1])
    return np.exp(out)


# The literal "snap" idea: per scanline, join the two background points either side of a hole with a cubic whose end slopes match theirs
def fillHermite(depth, occluded, slopeSpan=3, ring=1):
    known = np.isfinite(depth) & ~cv2.dilate(occluded.astype(np.uint8), np.ones((2 * ring + 1,) * 2, np.uint8)).astype(bool)
    logDepth = np.log(np.where(np.isfinite(depth), depth, 1.0))
    total = np.zeros(depth.shape)
    weight = np.zeros(depth.shape)
    for transpose in (False, True):
        k = known.T if transpose else known
        z = logDepth.T if transpose else logDepth
        acc = np.zeros(k.shape)
        wacc = np.zeros(k.shape)
        for r in range(k.shape[0]):
            row = k[r]
            col = 0
            n = len(row)
            while col < n:
                if row[col]:
                    col += 1
                    continue
                start = col
                while col < n and not row[col]:
                    col += 1
                a, b = start - 1, col
                if a - slopeSpan < 0 or b + slopeSpan >= n or not row[a - slopeSpan:a + 1].all() or not row[b:b + slopeSpan + 1].all():
                    continue
                za, zb = z[r, a], z[r, b]
                sa = (z[r, a] - z[r, a - slopeSpan]) / slopeSpan
                sb = (z[r, b + slopeSpan] - z[r, b]) / slopeSpan
                span = b - a
                t = (np.arange(start, b) - a) / span
                h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
                acc[r, start:b] = h00 * za + h10 * span * sa + h01 * zb + h11 * span * sb
                wacc[r, start:b] = 1.0 / span
        total += (acc * wacc).T if transpose else acc * wacc
        weight += wacc.T if transpose else wacc
    out = np.where(weight > 0, total / np.maximum(weight, 1e-12), logDepth)
    return np.where(weight > 0, np.exp(out), np.nan)


def normalsOf(depth, focal):
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    points = np.stack([(u + 0.5 - w / 2) / focal * depth, (v + 0.5 - h / 2) / focal * depth, depth], -1)
    dx = np.gradient(points, axis=1)
    dy = np.gradient(points, axis=0)
    n = np.cross(dx, dy)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


net = loadDepthFill()
methods = {"closing": fillClosing, "biharmonic": fillBiharmonic, "hermite": fillHermite, "selected": None}
if net is not None:
    methods.update({"learned": None, "selectedLearned": None})
results = {m: {"absRel": [], "angle": []} for m in methods}
for name in sys.argv[1:] or ["head", "armadillo", "bunny", "monkey", "avocado", "helmet"]:
    truth, focal = renderDepth(name)
    mask = np.isfinite(truth)
    trueNormals = normalsOf(truth, focal)
    for trial in range(4):
        rng = np.random.default_rng(trial)
        occluded = randomOccluders(cv2.erode(mask.astype(np.uint8), np.ones((9, 9))).astype(bool), rng) & mask
        observed = np.where(occluded, truth * 0.8, truth)
        observed[~mask] = np.nan
        # The fills see the occluder as near geometry; the hidden truth is the surface behind it
        withOccluder = observed.copy()
        hiddenOnly = np.where(occluded, np.nan, observed)
        scored = occluded & bothSides(mask & ~occluded) & (cv2.erode(occluded.astype(np.uint8), np.ones((3, 3))) > 0)
        for m, fn in methods.items():
            if m == "selected":
                filled, _, _ = selectHiddenDepth(withOccluder, occluded, mask & ~occluded, backgroundDepth(withOccluder))
            elif m == "selectedLearned":
                filled, _, _ = selectHiddenDepth(withOccluder, occluded, mask & ~occluded, backgroundDepth(withOccluder), net)
            elif m == "learned":
                filled = slopeContinuousFill(hiddenOnly, occluded, mask & ~occluded, net=net)
            else:
                filled = fn(withOccluder if m == "closing" else hiddenOnly, occluded)
            valid = scored & np.isfinite(filled)
            err = np.abs(filled - truth)[valid] / truth[valid]
            ang = np.degrees(np.arccos(np.clip((normalsOf(np.where(occluded, filled, truth), focal) * trueNormals).sum(-1), -1, 1)))[valid]
            cover = valid.sum() / max(scored.sum(), 1)
            results[m]["absRel"].append(err)
            results[m]["angle"].append(ang)
            results[m].setdefault("cover", []).append(cover)
        print(name, trial, flush=True)
    for m in methods:
        e = np.concatenate(results[m]["absRel"][-4:]); a = np.concatenate(results[m]["angle"][-4:])
        print(f"  {name:10s} {m:10s} absRel med {np.median(e):.4f} p90 {np.percentile(e,90):.4f}  angle med {np.nanmedian(a):5.1f} p90 {np.nanpercentile(a,90):5.1f}", flush=True)
print("ALL")
for m in methods:
    e = np.concatenate(results[m]["absRel"]); a = np.concatenate(results[m]["angle"])
    print(f"{m:10s} absRel med {np.median(e):.4f} p90 {np.percentile(e,90):.4f}  angle med {np.nanmedian(a):5.1f} p90 {np.nanpercentile(a,90):5.1f} coverage {np.mean(results[m]['cover']):.2f}")
