from __future__ import annotations

import time

import cv2
import numpy as np

from yor.reconstruction.texture import PhotoCamera, SynthesizedView

# Test-time adversarial detail synthesis (L1 + PatchGAN hinge) for unseen surfaces; networks live for one job and are never saved


def renderColours(positions: np.ndarray, faces: np.ndarray, colors: np.ndarray, camera: PhotoCamera, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit, triangle, weights, distance = camera.cast(positions, faces, side)
    image = np.einsum("hwk,hwkc->hwc", weights, colors[faces[triangle]].astype(np.float64))
    return np.where(hit[..., None], image, 128.0).astype(np.float32), hit, distance


def buildNetworks(width: int, blocks: int):
    import torch
    from torch import nn
    from torch.nn.utils import spectral_norm

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"), nn.LeakyReLU(0.2), nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"))

        def forward(self, x):
            return x + self.body(x)

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            # Input: model colours plus one noise channel, so texture can vary where the input is flat
            self.net = nn.Sequential(nn.Conv2d(4, width, 3, padding=1, padding_mode="reflect"), nn.LeakyReLU(0.2), *[Residual() for _ in range(blocks)], nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"))

        def forward(self, colours):
            noise = torch.randn_like(colours[:, :1])
            return torch.clamp(colours + torch.tanh(self.net(torch.cat([colours, noise], 1))), -1, 1)

    discriminator = nn.Sequential(
        spectral_norm(nn.Conv2d(3, 32, 4, 2, 1)), nn.LeakyReLU(0.2), spectral_norm(nn.Conv2d(32, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
        spectral_norm(nn.Conv2d(64, 128, 4, 1, 1)), nn.LeakyReLU(0.2), spectral_norm(nn.Conv2d(128, 1, 4, 1, 1)),
    )
    return Generator(), discriminator


def toTensor(image: np.ndarray):
    import torch

    return torch.from_numpy(image.transpose(2, 0, 1)[None].copy()).float() / 127.5 - 1


def toImage(tensor) -> np.ndarray:
    return ((tensor[0].detach().numpy().transpose(1, 2, 0) + 1) * 127.5).clip(0, 255).astype(np.float32)


# Corner positions of crops that lie (almost) entirely inside the allowed region
def cropCorners(region: np.ndarray, crop: int, minCoverage: float = 0.9) -> np.ndarray:
    coverage = cv2.boxFilter(region.astype(np.float32), -1, (crop, crop), normalize=True, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    rows, columns = np.nonzero(coverage[: region.shape[0] - crop + 1, : region.shape[1] - crop + 1] >= minCoverage)
    return np.stack([rows, columns], 1)


def trainGenerator(source: np.ndarray, target: np.ndarray, region: np.ndarray, config: dict, seed: int, adversarial: bool = True):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    crop, batch, iterations = int(config.get("crop", 64)), int(config.get("batch", 8)), int(config.get("iterations", 800))
    corners = cropCorners(region, crop)
    if len(corners) < batch:
        raise ValueError("too little seen surface to train detail synthesis")
    generator, discriminator = buildNetworks(int(config.get("width", 32)), int(config.get("blocks", 4)))
    optimizerG = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizerD = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    sourceTensor, targetTensor = toTensor(source), toTensor(target)
    regionTensor = torch.from_numpy(region.astype(np.float32))[None, None]
    l1Weight, adversarialWeight = float(config.get("l1Weight", 10.0)), float(config.get("adversarialWeight", 1.0)) if adversarial else 0.0
    history = []
    for step in range(iterations):
        picks = corners[rng.integers(0, len(corners), batch)]
        take = lambda t: torch.cat([t[:, :, r : r + crop, c : c + crop] for r, c in picks])
        inputs, real, weight = take(sourceTensor), take(targetTensor), take(regionTensor)
        fake = generator(inputs)
        if adversarialWeight > 0:
            optimizerD.zero_grad()
            lossD = torch.relu(1 - discriminator(real)).mean() + torch.relu(1 + discriminator(fake.detach())).mean()
            lossD.backward()
            optimizerD.step()
        optimizerG.zero_grad()
        reconstruction = (torch.abs(fake - real) * weight).sum() / (weight.sum() * 3 + 1e-6)
        lossG = l1Weight * reconstruction + (adversarialWeight * -discriminator(fake).mean() if adversarialWeight > 0 else 0)
        lossG.backward()
        optimizerG.step()
        if step % 50 == 0 or step == iterations - 1:
            history.append({"step": step, "l1": float(reconstruction.detach()), **({"lossD": float(lossD.detach())} if adversarialWeight > 0 else {})})
    generator.eval()
    return generator, history


def applyGenerator(generator, image: np.ndarray, seed: int) -> np.ndarray:
    import torch

    torch.manual_seed(seed)
    with torch.no_grad():
        return toImage(generator(toTensor(image)))


# Front render of the model colours paired with the photo, both at `side`, and the seen-surface training region
def pairedFront(positions: np.ndarray, faces: np.ndarray, colors: np.ndarray, camera: PhotoCamera, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rendered, hit, _ = renderColours(positions, faces, colors, camera, side)
    photo = cv2.resize(camera.image, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    foreground = cv2.resize(camera.mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    region = hit & cv2.erode(foreground, np.ones((7, 7), np.uint8)).astype(bool)
    return rendered, photo, region


def synthesizeViews(positions: np.ndarray, faces: np.ndarray, colors: np.ndarray, camera: PhotoCamera, config: dict, seed: int = 0) -> tuple[list[SynthesizedView], dict]:
    started = time.perf_counter()
    side = int(config.get("side", 768))
    rendered, photo, region = pairedFront(positions, faces, colors, camera, side)
    generator, history = trainGenerator(rendered, photo, region, config, seed, adversarial=config.get("adversarial", True))
    trainSeconds = time.perf_counter() - started
    views = []
    radius = float(np.linalg.norm(camera.position))
    base = np.arctan2(camera.position[1], camera.position[0])
    for offset in config.get("azimuthsDegrees", [90, 180, 270]):
        angle = base + np.radians(offset)
        position = np.array([radius * np.cos(angle), radius * np.sin(angle), camera.position[2]])
        virtual = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), position, camera.up, camera.fovyDegrees)
        image, hit, distance = renderColours(positions, faces, colors, virtual, side)
        synthesised = applyGenerator(generator, image, seed + len(views) + 1)
        views.append(SynthesizedView(PhotoCamera(synthesised, hit, position, camera.up, camera.fovyDegrees), distance))
    return views, {"trainSeconds": round(trainSeconds, 2), "totalSeconds": round(time.perf_counter() - started, 2), "views": len(views), "side": side, "adversarial": bool(config.get("adversarial", True)), "finalL1": history[-1]["l1"], "iterations": int(config.get("iterations", 800))}


def highFrequencyRatio(image: np.ndarray, reference: np.ndarray, region: np.ndarray) -> float:
    detail = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 2)).mean(axis=2)
    return float(detail(image)[region].std() / max(detail(reference)[region].std(), 1e-6))


# Sliced Wasserstein distance between 7x7 patch distributions (lower = more photo-like local texture statistics)
def slicedWasserstein(image: np.ndarray, reference: np.ndarray, region: np.ndarray, seed: int = 0, patches: int = 4000, projections: int = 64) -> float:
    rng = np.random.default_rng(seed)
    corners = cropCorners(region, 7, 1.0)
    if len(corners) < 50:
        return float("nan")
    take = lambda img, picks: np.stack([img[r : r + 7, c : c + 7].ravel() for r, c in picks])
    first, second = take(image, corners[rng.integers(0, len(corners), patches)]), take(reference, corners[rng.integers(0, len(corners), patches)])
    first = (first - first.mean(1, keepdims=True)) / 255.0
    second = (second - second.mean(1, keepdims=True)) / 255.0
    directions = rng.normal(size=(first.shape[1], projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    return float(np.abs(np.sort(first @ directions, 0) - np.sort(second @ directions, 0)).mean() * 1000)


# Hold-out test: train on the left of the seen surface, score the right, for model colours, L1-only and adversarial generators
def holdoutEvaluation(positions: np.ndarray, faces: np.ndarray, colors: np.ndarray, camera: PhotoCamera, config: dict, seed: int = 0) -> dict:
    from yor.evaluation.photometric import maskedSsim, psnr

    side = int(config.get("side", 768))
    rendered, photo, region = pairedFront(positions, faces, colors, camera, side)
    columns = np.nonzero(region.any(axis=0))[0]
    split = int(np.percentile(np.nonzero(region)[1], 65)) if len(columns) else side // 2
    train, test = region.copy(), region.copy()
    train[:, split - 8 :] = False
    test[:, : split + 8] = False
    results = {"split": split, "trainPixels": int(train.sum()), "testPixels": int(test.sum())}
    candidates = {"model": rendered}
    for name, adversarial in (("l1", False), ("adversarial", True)):
        started = time.perf_counter()
        generator, history = trainGenerator(rendered, photo, train, config, seed, adversarial)
        candidates[name] = applyGenerator(generator, rendered, seed + 99)
        results[f"{name}TrainSeconds"] = round(time.perf_counter() - started, 2)
    for name, image in candidates.items():
        results[name] = {"psnr": psnr(image, photo, test), "ssim": maskedSsim(image, photo, test), "highFrequencyRatio": highFrequencyRatio(image, photo, test), "patchSwd": slicedWasserstein(image, photo, test, seed)}
    results["images"] = {name: image for name, image in candidates.items()} | {"photo": photo, "test": test}
    return results
