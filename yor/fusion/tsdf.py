from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yor.core.cameras import CameraPose, Intrinsics, projectPoints
from yor.core.representation import GeometryBundle, Provenance, Units

# Weight channels let measured-only extraction ignore prior/generative evidence
evidenceChannels = ("measured", "monocular", "generative")
channelProvenance = {"measured": Provenance.MULTIVIEW_ESTIMATED, "monocular": Provenance.MONOCULAR_ESTIMATED, "generative": Provenance.GENERATIVE}


@dataclass
class TsdfConfig:
    voxelSize: float
    truncation: float
    origin: np.ndarray
    dimensions: tuple[int, int, int]
    maxWeight: float = 1e4

    @property
    def voxelCount(self) -> int:
        return int(np.prod(self.dimensions))

    def memoryBytes(self) -> int:
        return self.voxelCount * (4 + 4 * len(evidenceChannels) + 3 * 4)

    @classmethod
    def fromBounds(cls, minCorner: np.ndarray, maxCorner: np.ndarray, voxelSize: float, truncationVoxels: float = 4.0, memoryBudgetBytes: int = 2 * 1024**3) -> TsdfConfig:
        extent = np.asarray(maxCorner) - np.asarray(minCorner)
        dims = np.ceil(extent / voxelSize).astype(int) + 1
        config = cls(voxelSize, truncationVoxels * voxelSize, np.asarray(minCorner, dtype=np.float64), tuple(int(d) for d in dims))
        while config.memoryBytes() > memoryBudgetBytes:
            voxelSize *= 1.25
            dims = np.ceil(extent / voxelSize).astype(int) + 1
            config = cls(voxelSize, truncationVoxels * voxelSize, np.asarray(minCorner, dtype=np.float64), tuple(int(d) for d in dims))
        return config


class TsdfVolume:
    def __init__(self, config: TsdfConfig):
        self.config = config
        shape = config.dimensions
        self.distance = np.ones(shape, dtype=np.float32)
        self.weights = {c: np.zeros(shape, dtype=np.float32) for c in evidenceChannels}
        self.colorSum = np.zeros(shape + (3,), dtype=np.float32)
        grid = np.stack(np.meshgrid(*[np.arange(d) for d in shape], indexing="ij"), axis=-1).reshape(-1, 3)
        self.voxelCenters = (config.origin + grid * config.voxelSize).astype(np.float64)
        self.integrations = 0

    @property
    def totalWeight(self) -> np.ndarray:
        return sum(self.weights.values())

    # D_new = (W_old D_old + w_i d_i) / (W_old + w_i),  W_new = W_old + w_i, with per-pixel weights w_i
    def integrate(self, depth: np.ndarray, intrinsics: Intrinsics, pose: CameraPose, pixelWeights: np.ndarray | None = None, color: np.ndarray | None = None, channel: str = "measured") -> int:
        if channel not in self.weights:
            raise ValueError(f"unknown evidence channel {channel}")
        height, width = depth.shape
        pixels, voxelDepth = projectPoints(intrinsics, pose, self.voxelCenters)
        u = np.round(pixels[:, 0]).astype(np.int64)
        v = np.round(pixels[:, 1]).astype(np.int64)
        inView = (voxelDepth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        indices = np.flatnonzero(inView)
        measured = depth[v[indices], u[indices]]
        valid = np.isfinite(measured) & (measured > 0)
        indices, measured = indices[valid], measured[valid]
        signedDistance = measured - voxelDepth[indices]
        keep = signedDistance >= -self.config.truncation
        indices, signedDistance = indices[keep], signedDistance[keep]
        truncated = np.minimum(1.0, signedDistance / self.config.truncation).astype(np.float32)
        sampleWeight = np.ones(len(indices), dtype=np.float32)
        if pixelWeights is not None:
            sampleWeight = pixelWeights[v[indices], u[indices]].astype(np.float32)
        positive = sampleWeight > 0
        indices, truncated, sampleWeight = indices[positive], truncated[positive], sampleWeight[positive]
        flatDistance = self.distance.reshape(-1)
        flatChannel = self.weights[channel].reshape(-1)
        oldTotal = self.totalWeight.reshape(-1)[indices]
        flatDistance[indices] = (oldTotal * flatDistance[indices] + sampleWeight * truncated) / (oldTotal + sampleWeight)
        flatChannel[indices] = np.minimum(flatChannel[indices] + sampleWeight, self.config.maxWeight)
        if color is not None:
            flatColor = self.colorSum.reshape(-1, 3)
            flatColor[indices] += sampleWeight[:, None] * color[v[indices], u[indices]].astype(np.float32)
        self.integrations += 1
        return int(len(indices))

    def extractMesh(self, channels: tuple[str, ...] = evidenceChannels, minWeight: float = 0.5) -> GeometryBundle:
        from skimage.measure import marching_cubes

        weight = sum(self.weights[c] for c in channels)
        volume = np.where(weight >= minWeight, self.distance, np.nan).astype(np.float32)
        if not np.isfinite(volume).any() or np.nanmin(volume) > 0 or np.nanmax(volume) < 0:
            raise ValueError("TSDF contains no zero crossing for the requested evidence channels")
        mask = np.isfinite(volume)
        vertices, faces, normals, _ = marching_cubes(np.nan_to_num(volume, nan=1.0), level=0.0, mask=mask, allow_degenerate=False)
        # Each vertex lies on a voxel edge; drop faces touching an edge with an unobserved endpoint (spurious inner shells)
        dims = np.array(self.config.dimensions) - 1
        lower = np.clip(np.floor(vertices).astype(int), 0, dims)
        upper = np.clip(np.ceil(vertices).astype(int), 0, dims)
        vertexValid = mask[tuple(lower.T)] & mask[tuple(upper.T)]
        faces = faces[vertexValid[faces].all(axis=1)]
        used = np.unique(faces)
        remap = -np.ones(len(vertices), dtype=np.int64)
        remap[used] = np.arange(len(used))
        vertices, normals, faces = vertices[used], normals[used], remap[faces]
        if len(faces) == 0:
            raise ValueError("TSDF surface has no fully observed faces")
        worldVertices = self.config.origin + vertices * self.config.voxelSize
        voxelIndex = np.clip(np.round(vertices).astype(int), 0, np.array(self.config.dimensions) - 1)
        lookup = tuple(voxelIndex.T)
        channelWeights = np.stack([self.weights[c][lookup] for c in evidenceChannels], axis=1)
        dominant = np.argmax(channelWeights, axis=1)
        provenance = np.array([int(channelProvenance[evidenceChannels[d]]) for d in dominant], dtype=np.uint8)
        totalAtVertex = channelWeights.sum(axis=1)
        colors = self.colorSum[lookup] / np.maximum(totalAtVertex[:, None], 1e-6)
        bundle = GeometryBundle(worldVertices, faces[:, ::-1].copy(), metadata={"source": "tsdf", "channels": list(channels), "voxelSize": self.config.voxelSize})
        bundle.setAttribute("normals", -normals)
        bundle.setAttribute("provenance", provenance)
        bundle.setAttribute("confidence", 1.0 - np.exp(-totalAtVertex / 5.0))
        bundle.setAttribute("observationCount", np.round(totalAtVertex).astype(np.uint32))
        if self.colorSum.any():
            bundle.setAttribute("colors", np.clip(colors, 0, 255).astype(np.uint8))
        bundle.units = Units.ARBITRARY
        return bundle
