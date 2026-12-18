from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np


# How a sample came to exist; independent of how certain it is
class Provenance(IntEnum):
    TRIANGULATED = 0
    MULTIVIEW_ESTIMATED = 1
    MONOCULAR_ESTIMATED = 2
    FIDUCIAL_CONSTRAINED = 3
    GENERATIVE = 4
    INTERPOLATED = 5
    EXTRAPOLATED = 6
    REPAIR_GENERATED = 7
    UNKNOWN = 255

    @property
    def isObserved(self) -> bool:
        return self in (Provenance.TRIANGULATED, Provenance.MULTIVIEW_ESTIMATED, Provenance.FIDUCIAL_CONSTRAINED)


class Units:
    METER = "meter"
    MILLIMETER = "millimeter"
    ARBITRARY = "arbitrary"


# Per-element attribute schema: name -> (dtype, trailing shape)
attributeSchema: dict[str, tuple[Any, tuple[int, ...]]] = {
    "normals": (np.float32, (3,)),
    "colors": (np.uint8, (3,)),
    "covariance": (np.float32, (6,)),
    "observationCount": (np.uint32, ()),
    "observationIds": (np.int64, (-1,)),
    "confidence": (np.float32, ()),
    "uncertainty": (np.float32, ()),
    "semanticLabel": (np.int32, ()),
    "instanceId": (np.int32, ()),
    "modelId": (np.int16, ()),
    "sourceId": (np.int32, ()),
    "provenance": (np.uint8, ()),
    "timestamp": (np.float64, ()),
    # Ray-distance ratio applied by single-view relief transfer (1 = untouched); lets the texture map find the undisplaced surface
    "reliefRatio": (np.float32, ()),
    # 1 where a generated shape prior has its own eyeglasses frame (single-view texturing colours it from the photo's frame)
    "glassesFrame": (np.uint8, ()),
}


@dataclass
class GeometryBundle:
    positions: np.ndarray
    faces: np.ndarray | None = None
    attributes: dict[str, np.ndarray] = field(default_factory=dict)
    coordinateFrame: str = "world"
    units: str = Units.ARBITRARY
    metricCalibrated: bool = False
    scaleSource: str | None = None
    modelRegistry: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.ascontiguousarray(self.positions, dtype=np.float32).reshape(-1, 3)
        if self.faces is not None:
            self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)
        for name, values in list(self.attributes.items()):
            self.setAttribute(name, values)

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def isMesh(self) -> bool:
        return self.faces is not None and len(self.faces) > 0

    def setAttribute(self, name: str, values: np.ndarray) -> None:
        if name not in attributeSchema:
            raise KeyError(f"unknown attribute '{name}'")
        dtype, shape = attributeSchema[name]
        array = np.asarray(values)
        if array.shape[0] != self.count:
            raise ValueError(f"attribute '{name}' has {array.shape[0]} rows, expected {self.count}")
        if shape and shape[0] != -1 and array.shape[1:] != shape:
            raise ValueError(f"attribute '{name}' has shape {array.shape[1:]}, expected {shape}")
        self.attributes[name] = np.ascontiguousarray(array, dtype=dtype)

    def get(self, name: str) -> np.ndarray | None:
        return self.attributes.get(name)

    def fillProvenance(self, provenance: Provenance) -> None:
        self.setAttribute("provenance", np.full(self.count, int(provenance), dtype=np.uint8))

    def provenanceHistogram(self) -> dict[str, int]:
        values = self.get("provenance")
        if values is None:
            return {Provenance.UNKNOWN.name: self.count}
        uniqueValues, counts = np.unique(values, return_counts=True)
        return {Provenance(int(v)).name: int(c) for v, c in zip(uniqueValues, counts)}

    def subset(self, mask: np.ndarray) -> GeometryBundle:
        if self.isMesh:
            raise ValueError("subset() applies to point sets; use mesh tools for meshes")
        return GeometryBundle(
            positions=self.positions[mask],
            attributes={k: v[mask] for k, v in self.attributes.items()},
            coordinateFrame=self.coordinateFrame,
            units=self.units,
            metricCalibrated=self.metricCalibrated,
            scaleSource=self.scaleSource,
            modelRegistry=list(self.modelRegistry),
            metadata=dict(self.metadata),
        )

    def measuredOnly(self) -> GeometryBundle:
        values = self.get("provenance")
        if values is None:
            return self.subset(np.zeros(self.count, dtype=bool))
        observed = [int(p) for p in Provenance if p.isObserved]
        return self.subset(np.isin(values, observed))

    def applySimilarity(self, scale: float, rotation: np.ndarray, translation: np.ndarray) -> None:
        self.positions = (scale * (self.positions.astype(np.float64) @ rotation.T) + translation).astype(np.float32)
        normals = self.get("normals")
        if normals is not None:
            self.attributes["normals"] = (normals @ rotation.T).astype(np.float32)
        covariance = self.get("covariance")
        if covariance is not None:
            full = unpackCovariance(covariance)
            rotated = scale**2 * np.einsum("ij,njk,lk->nil", rotation, full, rotation)
            self.attributes["covariance"] = packCovariance(rotated)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        arrays = {"positions": self.positions}
        if self.faces is not None:
            arrays["faces"] = self.faces
        for name, values in self.attributes.items():
            arrays[f"attr_{name}"] = values
        header = {
            "coordinateFrame": self.coordinateFrame,
            "units": self.units,
            "metricCalibrated": self.metricCalibrated,
            "scaleSource": self.scaleSource,
            "modelRegistry": self.modelRegistry,
            "metadata": self.metadata,
            "formatVersion": 1,
        }
        arrays["header"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrays)
        return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")

    @classmethod
    def load(cls, path: str | Path) -> GeometryBundle:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(bytes(data["header"]).decode())
            attributes = {k[5:]: data[k] for k in data.files if k.startswith("attr_")}
            return cls(
                positions=data["positions"],
                faces=data["faces"] if "faces" in data.files else None,
                attributes=attributes,
                coordinateFrame=header["coordinateFrame"],
                units=header["units"],
                metricCalibrated=header["metricCalibrated"],
                scaleSource=header.get("scaleSource"),
                modelRegistry=header.get("modelRegistry", []),
                metadata=header.get("metadata", {}),
            )

    def summary(self) -> dict[str, Any]:
        bboxMin = self.positions.min(axis=0).tolist() if self.count else None
        bboxMax = self.positions.max(axis=0).tolist() if self.count else None
        return {
            "kind": "mesh" if self.isMesh else "points",
            "count": self.count,
            "faces": int(len(self.faces)) if self.faces is not None else 0,
            "units": self.units,
            "metricCalibrated": self.metricCalibrated,
            "scaleSource": self.scaleSource,
            "bboxMin": bboxMin,
            "bboxMax": bboxMax,
            "attributes": sorted(self.attributes),
            "provenance": self.provenanceHistogram(),
        }


def packCovariance(full: np.ndarray) -> np.ndarray:
    return np.stack([full[:, 0, 0], full[:, 0, 1], full[:, 0, 2], full[:, 1, 1], full[:, 1, 2], full[:, 2, 2]], axis=1).astype(np.float32)


def unpackCovariance(packed: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f = (packed[:, i].astype(np.float64) for i in range(6))
    return np.stack([np.stack([a, b, c], 1), np.stack([b, d, e], 1), np.stack([c, e, f], 1)], axis=1)
