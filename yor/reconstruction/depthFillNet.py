from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


# Weights come from scripts/train_depth_fill.py, trained on public scans and procedural shapes only, never on user data
def weightsPath() -> Path:
    return Path(os.environ.get("YOR_MODEL_DIR", ".models")) / "depth-fill" / "model.pt"


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.SiLU(), nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.SiLU())


# Small U-Net predicting a log-depth residual over the biharmonic fill inside the hole
class DepthFillNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = block(4, width), block(width, 2 * width), block(2 * width, 4 * width)
        self.mid = block(4 * width, 4 * width)
        self.dec3, self.dec2, self.dec1 = block(8 * width, 2 * width), block(4 * width, width), block(2 * width, width)
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(nn.functional.avg_pool2d(e1, 2))
        e3 = self.enc3(nn.functional.avg_pool2d(e2, 2))
        m = self.mid(nn.functional.avg_pool2d(e3, 2))
        up = lambda t: nn.functional.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([up(m), e3], 1))
        d2 = self.dec2(torch.cat([up(d3), e2], 1))
        d1 = self.dec1(torch.cat([up(d2), e1], 1))
        return self.out(d1)


# Per-crop normalisation: log depth relative to the median seen value, in units of its spread
def networkInput(baseLog: np.ndarray, observedLog: np.ndarray, known: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, float, float]:
    reference = float(np.median(observedLog[known])) if known.any() else float(np.median(baseLog))
    spread = float(max(np.std(baseLog[hole | known]), 1e-3))
    x = np.stack([(baseLog - reference) / spread, np.where(known, (observedLog - reference) / spread, 0.0), known.astype(np.float32), hole.astype(np.float32)])
    return x.astype(np.float32), reference, spread


def loadDepthFill() -> DepthFillNet | None:
    path = weightsPath()
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = DepthFillNet(state.get("width", 32))
    net.load_state_dict(state["model"])
    return net.eval()


# Runs on one crop; the crop is padded to a multiple of 8 and only hole pixels change
def learnedFill(net: DepthFillNet, baseLog: np.ndarray, observedLog: np.ndarray, known: np.ndarray, hole: np.ndarray) -> np.ndarray:
    x, _, spread = networkInput(baseLog, observedLog, known, hole)
    height, width = baseLog.shape
    padY, padX = (-height) % 8, (-width) % 8
    x = np.pad(x, ((0, 0), (0, padY), (0, padX)), mode="edge")
    with torch.no_grad():
        residual = net(torch.from_numpy(x)[None])[0, 0, :height, :width].numpy()
    return np.where(hole, baseLog + spread * residual, baseLog)
