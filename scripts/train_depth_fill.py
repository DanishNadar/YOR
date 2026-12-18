# Trains the learned hidden-depth fill: ray-cast depth of public scans and procedural shapes, random near occluders pasted over it (augmentation), residual over the biharmonic fill
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from yor.evaluation.views import lookAt
from yor.reconstruction.depthFillNet import DepthFillNet, networkInput, weightsPath
from yor.reconstruction.pointmap import slopeContinuousFill

renderSide, cropSide = 128, 96
trainMeshes = ["armadillo", "bunny", "monkey", "avocado"]
heldOutMeshes = ["head", "helmet"]
meshCache: dict = {}


def normalised(mesh: o3d.geometry.TriangleMesh) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, np.float64)
    vertices = vertices - (vertices.min(0) + vertices.max(0)) / 2
    vertices /= np.linalg.norm(vertices, axis=1).max()
    return vertices.astype(np.float32), np.asarray(mesh.triangles, np.uint32)


def scanMesh(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name not in meshCache:
        meshCache[name] = normalised(o3d.io.read_triangle_mesh(str(root / "data" / "single-view-gt" / name / "reference.ply")))
    return meshCache[name]


def randomRotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


# A few overlapping primitives: creases, concavities and occluding contours a single scan lacks
def proceduralMesh(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    combined = o3d.geometry.TriangleMesh()
    for _ in range(rng.integers(2, 7)):
        kind = rng.integers(5)
        size = rng.uniform(0.2, 0.6)
        if kind == 0:
            part = o3d.geometry.TriangleMesh.create_sphere(size, 24)
        elif kind == 1:
            part = o3d.geometry.TriangleMesh.create_box(*rng.uniform(0.15, 0.8, 3))
        elif kind == 2:
            part = o3d.geometry.TriangleMesh.create_cylinder(size / 2, size * 2, 24)
        elif kind == 3:
            part = o3d.geometry.TriangleMesh.create_torus(size, size / 3, 24, 12)
        else:
            part = o3d.geometry.TriangleMesh.create_cone(size / 2, size * 1.5, 24)
        part.scale(rng.uniform(0.6, 1.4), np.zeros(3))
        part.rotate(randomRotation(rng), np.zeros(3))
        part.translate(rng.uniform(-0.5, 0.5, 3) - part.get_center())
        combined += part
    return normalised(combined)


def renderDepth(vertices: np.ndarray, faces: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces))
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    eye = direction * rng.uniform(2.2, 3.5)
    target = rng.normal(scale=0.1, size=3)
    up = rng.normal(size=3)
    right, cameraUp, forward = lookAt(eye, target, up)
    focal = (renderSide / 2) / np.tan(np.radians(40) / 2)
    grid = (np.arange(renderSide) + 0.5 - renderSide / 2) / focal
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * cameraUp
    norms = np.linalg.norm(directions, axis=-1)
    rays = np.concatenate([np.broadcast_to(eye, directions.shape), directions / norms[..., None]], -1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.where(np.isfinite(t), t / norms, np.nan)


def randomOccluders(region: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    occluders = np.zeros(region.shape, np.uint8)
    ys, xs = np.nonzero(region)
    for _ in range(rng.integers(1, 5)):
        i = rng.integers(len(ys))
        cy, cx = int(ys[i]), int(xs[i])
        kind = rng.integers(4)
        if kind == 0:
            cv2.circle(occluders, (cx, cy), int(rng.integers(3, 14)), 1, -1)
        elif kind == 1:
            angle = rng.uniform(0, np.pi)
            half = np.array([np.cos(angle), np.sin(angle)]) * rng.integers(10, 45) / 2
            cv2.line(occluders, (int(cx - half[0]), int(cy - half[1])), (int(cx + half[0]), int(cy + half[1])), 1, int(rng.integers(2, 6)))
        elif kind == 2:
            cv2.ellipse(occluders, (cx, cy), (int(rng.integers(5, 18)), int(rng.integers(3, 9))), rng.uniform(0, 180), 0, 360, 1, -1)
        else:
            points = np.array([cx, cy]) + rng.integers(-14, 15, size=(rng.integers(3, 7), 2))
            cv2.fillPoly(occluders, [points.astype(np.int32)], 1)
    return occluders.astype(bool) & region


def makeSample(task: tuple[str, int]) -> dict | None:
    source, seed = task
    rng = np.random.default_rng(seed)
    vertices, faces = proceduralMesh(rng) if source == "procedural" else scanMesh(source)
    depth = renderDepth(vertices, faces, rng)
    mask = np.isfinite(depth)
    if mask.mean() < 0.15:
        return None
    ys, xs = np.nonzero(mask)
    i = rng.integers(len(ys))
    y0 = int(np.clip(ys[i] - cropSide // 2, 0, renderSide - cropSide))
    x0 = int(np.clip(xs[i] - cropSide // 2, 0, renderSide - cropSide))
    depth, mask = depth[y0:y0 + cropSide, x0:x0 + cropSide], mask[y0:y0 + cropSide, x0:x0 + cropSide]
    hole = randomOccluders(cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), rng)
    if hole.sum() < 20 or mask.mean() < 0.3:
        return None
    # Estimated depth is noisy: a smooth multiplicative bend plus pixel noise on what is seen
    bend = cv2.resize(rng.normal(scale=0.004, size=(4, 4)), (cropSide, cropSide), interpolation=cv2.INTER_CUBIC)
    observed = np.where(mask, depth * np.exp(bend + rng.normal(scale=rng.uniform(0, 0.002), size=depth.shape)), np.nan)
    known = mask & ~hole
    base = slopeContinuousFill(observed, hole, known)
    truthLog = np.log(np.where(mask, depth, 1.0))
    observedLog = np.log(np.where(known, observed, 1.0))
    baseLog = np.log(np.where(np.isfinite(base) & (base > 0), base, 1.0))
    return {"base": baseLog.astype(np.float32), "observed": observedLog.astype(np.float32), "known": known, "hole": hole, "truth": truthLog.astype(np.float32), "lossMask": hole & mask}


def buildSet(sources: list[str], count: int, seedOffset: int, workers: int) -> dict:
    tasks = [(sources[k % len(sources)], seedOffset + k) for k in range(int(count * 1.6))]
    samples = []
    with Pool(workers) as pool:
        for sample in pool.imap_unordered(makeSample, tasks, chunksize=8):
            if sample is not None:
                samples.append(sample)
            if len(samples) >= count:
                pool.terminate()
                break
    return {key: np.stack([s[key] for s in samples]) for key in samples[0]}


def tensors(data: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs, references, spreads = [], [], []
    for b, o, k, h in zip(data["base"], data["observed"], data["known"], data["hole"]):
        x, reference, spread = networkInput(b, o, k, h)
        inputs.append(x)
        references.append(reference)
        spreads.append(spread)
    spreads = np.array(spreads, np.float32)[:, None, None, None]
    target = (data["truth"][:, None] - data["base"][:, None]) / spreads
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(target.astype(np.float32)), torch.from_numpy(data["lossMask"][:, None].astype(np.float32)), torch.from_numpy(spreads), torch.from_numpy(data["truth"][:, None] - data["base"][:, None])


def residualLoss(prediction: torch.Tensor, target: torch.Tensor, lossMask: torch.Tensor) -> torch.Tensor:
    error = (prediction - target) * lossMask
    value = error.abs().sum() / lossMask.sum().clamp(min=1)
    # Slope term: the fill should also match the hidden surface's gradient, which sets its normals
    gx = (error[..., 1:] - error[..., :-1]) * lossMask[..., 1:] * lossMask[..., :-1]
    gy = (error[..., 1:, :] - error[..., :-1, :]) * lossMask[..., 1:, :] * lossMask[..., :-1, :]
    return value + (gx.abs().sum() + gy.abs().sum()) / lossMask.sum().clamp(min=1)


# Median relative depth error inside the holes, before (biharmonic) and after the learned residual
def evaluate(net: DepthFillNet, data: tuple) -> dict:
    inputs, target, lossMask, spreads, residualLog = data
    with torch.no_grad():
        prediction = torch.cat([net(inputs[i:i + 64]) for i in range(0, len(inputs), 64)])
    inside = lossMask.bool()
    before = (torch.exp(residualLog) - 1).abs()[inside]
    after = (torch.exp(residualLog - prediction * spreads) - 1).abs()[inside]
    return {"biharmonicAbsRelMedian": float(before.median()), "learnedAbsRelMedian": float(after.median()), "biharmonicAbsRelP90": float(before.quantile(0.9)), "learnedAbsRelP90": float(after.quantile(0.9))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cache", type=Path, default=root / ".models" / "depth-fill" / "dataset.npz")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    weightsPath().parent.mkdir(parents=True, exist_ok=True)
    if args.cache.exists():
        stored = np.load(args.cache)
        train = {k[6:]: stored[k] for k in stored.files if k.startswith("train_")}
        val = {k[4:]: stored[k] for k in stored.files if k.startswith("val_")}
    else:
        start = time.time()
        train = buildSet(trainMeshes + ["procedural"] * 4, args.train, 0, args.workers)
        val = buildSet(heldOutMeshes, args.val, 10_000_000, args.workers)
        np.savez_compressed(args.cache, **{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in val.items()})
        print(f"dataset {len(train['base'])} train / {len(val['base'])} held-out in {time.time() - start:.0f} s", flush=True)
    trainData, valData = tensors(train), tensors(val)
    net = DepthFillNet(args.width)
    optimiser = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=args.epochs * ((len(trainData[0]) + 31) // 32))
    history = []
    for epoch in range(args.epochs):
        net.train()
        order = torch.randperm(len(trainData[0]))
        total = 0.0
        for i in range(0, len(order), 32):
            batch = order[i:i + 32]
            inputs, target, lossMask = trainData[0][batch], trainData[1][batch], trainData[2][batch]
            # Flips are free augmentation: hidden geometry has no preferred handedness
            if torch.rand(1) < 0.5:
                inputs, target, lossMask = inputs.flip(-1), target.flip(-1), lossMask.flip(-1)
            if torch.rand(1) < 0.5:
                inputs, target, lossMask = inputs.flip(-2), target.flip(-2), lossMask.flip(-2)
            loss = residualLoss(net(inputs), target, lossMask)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(batch)
        net.eval()
        scores = evaluate(net, valData)
        history.append({"epoch": epoch, "trainLoss": total / len(order), **scores})
        print(json.dumps(history[-1]), flush=True)
        # The latest epoch is kept, never the best one: choosing an epoch on the held-out scans would leak them into training
        torch.save({"model": net.state_dict(), "width": args.width, "trainedOn": trainMeshes + ["procedural"], "heldOut": heldOutMeshes, "epoch": epoch, "heldOutScores": scores}, weightsPath())
    (weightsPath().parent / "history.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
