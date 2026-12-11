from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yor.core.representation import GeometryBundle

meshFormats = ("glb", "gltf", "obj", "ply", "stl", "3mf")


def toTrimesh(bundle: GeometryBundle):
    import trimesh

    colors = bundle.get("colors")
    mesh = trimesh.Trimesh(bundle.positions, bundle.faces, vertex_normals=bundle.get("normals"), vertex_colors=colors, process=False)
    # Custom per-vertex attributes survive in glTF (as _NAME accessors) and PLY
    for name in ("provenance", "confidence", "uncertainty", "observationCount"):
        values = bundle.get(name)
        if values is not None:
            mesh.vertex_attributes[name] = values.astype(np.float32)
    return mesh


def exportMesh(bundle: GeometryBundle, basePath: Path, formats: list[str]) -> list[Path]:
    if not bundle.isMesh:
        raise ValueError("exportMesh requires a mesh; use exportPointCloud for point sets")
    basePath = Path(basePath)
    basePath.parent.mkdir(parents=True, exist_ok=True)
    mesh = toTrimesh(bundle)
    written = []
    for fileFormat in formats:
        if fileFormat not in meshFormats:
            raise ValueError(f"unsupported mesh format {fileFormat}")
        path = basePath.with_suffix(f".{fileFormat}")
        if fileFormat == "stl":
            # STL has no attributes; plain geometry only
            plain = mesh.copy()
            plain.vertex_attributes = {}
            plain.export(path)
        elif fileFormat == "gltf":
            files = mesh.export(file_type="gltf")
            for name, data in files.items():
                (path.parent / (path.name if name == "model.gltf" else name)).write_bytes(data)
        elif fileFormat == "3mf":
            plain = mesh.copy()
            plain.vertex_attributes = {}
            plain.export(path, file_type="3mf")
        else:
            mesh.export(path)
        written.append(path)
    sidecar = basePath.with_suffix(".geometry.json")
    sidecar.write_text(json.dumps({**bundle.summary(), "metadata": {k: v for k, v in bundle.metadata.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}}, indent=2, default=float))
    written.append(sidecar)
    return written


def exportPointCloud(bundle: GeometryBundle, path: Path) -> Path:
    import trimesh

    cloud = trimesh.PointCloud(bundle.positions, colors=bundle.get("colors"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud.export(path)
    return path
