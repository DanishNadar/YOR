from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yor.core.representation import GeometryBundle

meshFormats = ("glb", "gltf", "obj", "ply", "stl", "3mf")
# (up, capture viewing direction, capture position) of each frame; OpenCV camera frames are y-down, z-forward
frameViews = {"camera-opencv": ((0, -1, 0), (0, 0, 1), (0, 0, 0)), "sfm": ((0, -1, 0), (0, 0, 1), None), "triposr-object": ((0, 0, 1), (-1, 0, 0), None)}


# Rotation into glTF's convention (+y up, the capture camera looking down -z) and the capture position, for viewers and exports
def viewOrientation(bundle: GeometryBundle) -> dict | None:
    default = frameViews.get(bundle.coordinateFrame, (None, None, None))
    up = bundle.metadata.get("viewUp") or default[0]
    forward = bundle.metadata.get("viewForward") or default[1]
    if up is None or forward is None:
        return None
    up = np.asarray(up, float) / np.linalg.norm(up)
    back = -np.asarray(forward, float)
    back -= up * (back @ up)
    if np.linalg.norm(back) < 1e-6:
        return None
    back /= np.linalg.norm(back)
    rotation = np.stack([np.cross(up, back), up, back])
    origin = bundle.metadata.get("viewOrigin") or bundle.metadata.get("inputCameraPosition") or default[2]
    return {"rotation": rotation.tolist(), "origin": None if origin is None else [float(v) for v in origin]}


def toTrimesh(bundle: GeometryBundle, texture=None):
    import trimesh

    # A UV atlas splits vertices along chart seams; every per-vertex attribute follows the split through vertexMap
    order = texture.vertexMap if texture is not None else np.arange(len(bundle.positions))
    faces = texture.faces if texture is not None else bundle.faces
    normals = bundle.get("normals")
    colors = bundle.get("colors")
    mesh = trimesh.Trimesh(bundle.positions[order], faces, vertex_normals=None if normals is None else normals[order], vertex_colors=None if colors is None or texture is not None else colors, process=False)
    if texture is not None:
        from PIL import Image

        normalTexture = Image.fromarray(texture.normalImage) if getattr(texture, "normalImage", None) is not None else None
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(texture.image), normalTexture=normalTexture, metallicFactor=0.0, roughnessFactor=0.9)
        mesh.visual = trimesh.visual.TextureVisuals(uv=texture.uvs, material=material)
        if colors is not None:
            # Kept as a custom attribute for clients that cannot decode embedded images (React Native)
            mesh.vertex_attributes["color"] = (colors[order, :3] / 255.0).astype(np.float32)
    # Custom per-vertex attributes survive in glTF (as _NAME accessors) and PLY
    for name in ("provenance", "confidence", "uncertainty", "observationCount"):
        values = bundle.get(name)
        if values is not None:
            mesh.vertex_attributes[name] = values[order].astype(np.float32)
    return mesh


# A baked texture goes into glTF/GLB only; PLY, OBJ, STL and 3MF keep plain per-vertex colours
def exportMesh(bundle: GeometryBundle, basePath: Path, formats: list[str], texture=None) -> list[Path]:
    if not bundle.isMesh:
        raise ValueError("exportMesh requires a mesh; use exportPointCloud for point sets")
    basePath = Path(basePath)
    basePath.parent.mkdir(parents=True, exist_ok=True)
    mesh = toTrimesh(bundle)
    textured = toTrimesh(bundle, texture) if texture is not None else mesh
    orientation = viewOrientation(bundle)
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
        elif fileFormat in ("glb", "gltf") and orientation is not None:
            import trimesh

            # Vertices stay in the reconstruction frame; the node transform makes external tools show it upright
            transform = np.eye(4)
            transform[:3, :3] = orientation["rotation"]
            scene = trimesh.Scene()
            scene.add_geometry(textured, node_name="reconstruction", transform=transform)
            if fileFormat == "glb":
                path.write_bytes(scene.export(file_type="glb"))
            else:
                for name, data in scene.export(file_type="gltf").items():
                    (path.parent / (path.name if name == "model.gltf" else name)).write_bytes(data)
        elif fileFormat == "gltf":
            files = textured.export(file_type="gltf")
            for name, data in files.items():
                (path.parent / (path.name if name == "model.gltf" else name)).write_bytes(data)
        elif fileFormat == "3mf":
            plain = mesh.copy()
            plain.vertex_attributes = {}
            plain.export(path, file_type="3mf")
        elif fileFormat == "glb":
            textured.export(path)
        else:
            mesh.export(path)
        written.append(path)
    sidecar = basePath.with_suffix(".geometry.json")
    sidecar.write_text(json.dumps({**bundle.summary(), "coordinateFrame": bundle.coordinateFrame, "view": orientation, "metadata": {k: v for k, v in bundle.metadata.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}}, indent=2, default=float))
    written.append(sidecar)
    return written


# Named parts as separate objects (GLB with the baked texture, OBJ with its material, 3MF for slicers) next to the whole mesh
def exportComponents(bundle: GeometryBundle, vertexLabels: np.ndarray, names: list[str], basePath: Path, texture=None) -> list[Path]:
    import trimesh

    from yor.reconstruction.components import faceComponents

    basePath = Path(basePath)
    faceLabels = faceComponents(vertexLabels, bundle.faces)
    textured = toTrimesh(bundle, texture)
    plain = toTrimesh(bundle)
    plain.vertex_attributes = {}
    orientation = viewOrientation(bundle)
    transform = np.eye(4)
    if orientation is not None:
        transform[:3, :3] = orientation["rotation"]
    texturedScene, plainScene = trimesh.Scene(), trimesh.Scene()
    counts = {}
    for index, name in enumerate(names):
        members = np.nonzero(faceLabels == index)[0]
        if len(members) == 0:
            continue
        counts[name] = int(len(members))
        texturedScene.add_geometry(textured.submesh([members], append=True), geom_name=name, node_name=name, transform=transform)
        plainScene.add_geometry(plain.submesh([members], append=True), geom_name=name, node_name=name)
    written = []
    glb = basePath.with_name(basePath.name + "_parts.glb")
    glb.write_bytes(texturedScene.export(file_type="glb"))
    written.append(glb)
    obj = basePath.with_name(basePath.name + "_parts.obj")
    text, files = trimesh.exchange.obj.export_obj(texturedScene, include_texture=True, mtl_name=obj.stem + ".mtl", return_texture=True)
    # trimesh names images material_N.png; prefix them so variants exported side by side do not overwrite each other's
    renames = {name: f"{obj.stem}_{name}" for name in files if name.endswith(".png")}
    obj.write_text(text)
    for name, data in files.items():
        if name.endswith(".mtl"):
            content = data.decode()
            for old, new in renames.items():
                content = content.replace(old, new)
            data = content.encode()
        (obj.parent / renames.get(name, name)).write_bytes(data)
    written.append(obj)
    threeMf = basePath.with_name(basePath.name + "_parts.3mf")
    threeMf.write_bytes(plainScene.export(file_type="3mf"))
    written.append(threeMf)
    summary = basePath.with_name(basePath.name + "_parts.json")
    summary.write_text(json.dumps({"parts": counts, "source": "per-vertex classes: photo face classes where seen, the colour fill's hair/skin/clothing elsewhere, eyeglasses from the prior's frame"}, indent=1))
    written.append(summary)
    return written


def exportPointCloud(bundle: GeometryBundle, path: Path) -> Path:
    import trimesh

    cloud = trimesh.PointCloud(bundle.positions, colors=bundle.get("colors"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud.export(path)
    return path
