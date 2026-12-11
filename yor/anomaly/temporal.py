from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


# Interface for learned temporal predictors ẑ_t = f_Θ(z_{t−k:t−1}, P_t)
class TemporalPredictor(Protocol):
    def fit(self, sequences: list[np.ndarray], poses: list[np.ndarray] | None = None) -> dict: ...

    def predict(self, sequence: np.ndarray, poses: np.ndarray | None = None) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...


@dataclass
class TemporalConfig:
    window: int = 6
    hiddenSize: int = 64
    epochs: int = 60
    learningRate: float = 2e-3
    batchSize: int = 128
    geometricLambda: float = 1.0
    seed: int = 0


def buildWindows(sequence: np.ndarray, poses: np.ndarray | None, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inputs, conditions, targets = [], [], []
    for t in range(window, len(sequence)):
        inputs.append(sequence[t - window:t])
        conditions.append(poses[t] if poses is not None else np.zeros(1))
        targets.append(sequence[t])
    return np.array(inputs, dtype=np.float32), np.array(conditions, dtype=np.float32), np.array(targets, dtype=np.float32)


class GruForecaster:
    def __init__(self, featureCount: int, poseCount: int, config: TemporalConfig | None = None):
        import torch
        from torch import nn

        self.config = config or TemporalConfig()
        self.featureCount = featureCount
        self.poseCount = max(1, poseCount)
        torch.manual_seed(self.config.seed)

        class Network(nn.Module):
            def __init__(inner, features: int, poseDims: int, hidden: int):
                super().__init__()
                inner.gru = nn.GRU(features, hidden, batch_first=True)
                inner.head = nn.Sequential(nn.Linear(hidden + poseDims, hidden), nn.ReLU(), nn.Linear(hidden, features))

            def forward(inner, history, pose):
                _, state = inner.gru(history)
                return inner.head(torch.cat([state[-1], pose], dim=1))

        self.network = Network(featureCount, self.poseCount, self.config.hiddenSize)
        self.mean = np.zeros(featureCount, dtype=np.float32)
        self.std = np.ones(featureCount, dtype=np.float32)

    def normalize(self, sequence: np.ndarray) -> np.ndarray:
        return ((sequence - self.mean) / self.std).astype(np.float32)

    def fit(self, sequences: list[np.ndarray], poses: list[np.ndarray] | None = None) -> dict:
        import torch

        stacked = np.concatenate(sequences)
        self.mean = stacked.mean(axis=0).astype(np.float32)
        self.std = (stacked.std(axis=0) + 1e-6).astype(np.float32)
        parts = [buildWindows(self.normalize(s), None if poses is None else poses[i], self.config.window) for i, s in enumerate(sequences)]
        inputs = torch.from_numpy(np.concatenate([p[0] for p in parts]))
        conditions = torch.from_numpy(np.concatenate([p[1] for p in parts]).reshape(len(inputs), -1)[:, : self.poseCount])
        targets = torch.from_numpy(np.concatenate([p[2] for p in parts]))
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learningRate)
        generator = torch.Generator().manual_seed(self.config.seed)
        history = []
        self.network.train()
        for _ in range(self.config.epochs):
            order = torch.randperm(len(inputs), generator=generator)
            epochLoss = 0.0
            for start in range(0, len(inputs), self.config.batchSize):
                batch = order[start:start + self.config.batchSize]
                optimizer.zero_grad()
                loss = torch.mean((self.network(inputs[batch], conditions[batch]) - targets[batch]) ** 2)
                loss.backward()
                optimizer.step()
                epochLoss += float(loss.detach()) * len(batch)
            history.append(epochLoss / len(inputs))
        return {"trainingLoss": history, "windows": int(len(inputs))}

    def predict(self, sequence: np.ndarray, poses: np.ndarray | None = None) -> np.ndarray:
        import torch

        inputs, conditions, _ = buildWindows(self.normalize(sequence), poses, self.config.window)
        self.network.eval()
        with torch.no_grad():
            predicted = self.network(torch.from_numpy(inputs), torch.from_numpy(conditions.reshape(len(inputs), -1)[:, : self.poseCount])).numpy()
        return predicted

    # A_t = ||z_t − ẑ_t||² + λ E_geometric ; first `window` frames have no prediction and get 0
    def anomalyScores(self, sequence: np.ndarray, poses: np.ndarray | None = None, geometricEnergy: np.ndarray | None = None) -> np.ndarray:
        scores = np.zeros(len(sequence))
        if len(sequence) <= self.config.window:
            return scores
        predicted = self.predict(sequence, poses)
        scores[self.config.window:] = np.mean((self.normalize(sequence)[self.config.window:] - predicted) ** 2, axis=1)
        if geometricEnergy is not None:
            scores += self.config.geometricLambda * np.nan_to_num(geometricEnergy)
        return scores

    def save(self, path: Path) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.network.state_dict(), "mean": self.mean, "std": self.std, "featureCount": self.featureCount, "poseCount": self.poseCount, "config": asdict(self.config)}, path)

    @classmethod
    def load(cls, path: Path) -> GruForecaster:
        import torch

        payload = torch.load(path, weights_only=False)
        model = cls(payload["featureCount"], payload["poseCount"], TemporalConfig(**payload["config"]))
        model.network.load_state_dict(payload["state"])
        model.mean, model.std = payload["mean"], payload["std"]
        return model


def rocAuc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def writeEvaluation(path: Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=float))
