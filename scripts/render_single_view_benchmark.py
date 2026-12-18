# Single-image inputs with 3D ground truth from Open3D samples: Stanford Armadillo and Bunny, Khronos DamagedHelmet (CC-BY 4.0), Suzanne;
# and a human head: "Infinite, 3D Head Scan" by Lee Perry-Smith (CC-BY 3.0, via the three.js examples), fetched by scripts/download_test_data.py
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

# Rotation into the benchmark frame (z up, front facing +x toward the camera)
models = {
    "armadillo": ("ArmadilloMesh", "mesh", [[0, 0, -1], [-1, 0, 0], [0, 1, 0]], [0.62, 0.55, 0.45]),
    "bunny": ("BunnyMesh", "mesh", [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [0.75, 0.68, 0.58]),
    "helmet": ("DamagedHelmetModel", "model", [[0, 1, 0], [1, 0, 0], [0, 0, -1]], None),
    "monkey": ("MonkeyModel", "model", [[0, 0, 1], [1, 0, 0], [0, 1, 0]], None),
    "head": ("LeePerrySmith", "textured-file", [[0, 0, 1], [1, 0, 0], [0, 1, 0]], None),
}
headDir = Path(__file__).resolve().parents[1] / "data" / "datasets" / "LeePerrySmith"


def loadTexturedFile(directory: Path):
    import trimesh

    source = trimesh.load(directory / f"{directory.name}.glb", force="mesh", process=False)
    faces = source.faces
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(source.vertices), o3d.utility.Vector3iVector(faces))
    uvs = np.asarray(source.visual.uv)[faces.reshape(-1)]
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uvs)
    mesh.triangle_material_ids = o3d.utility.IntVector(np.zeros(len(source.faces), np.int32))
    # Smooth normals come from the welded surface; the UV split would crease them along every seam
    welded = trimesh.Trimesh(source.vertices, source.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    _, inverse = np.unique(np.round(source.vertices, 9), axis=0, return_inverse=True)
    _, weldedInverse = np.unique(np.round(welded.vertices, 9), axis=0, return_inverse=True)
    normalsByKey = np.zeros((inverse.max() + 1, 3))
    normalsByKey[weldedInverse.reshape(-1)] = welded.vertex_normals
    mesh.vertex_normals = o3d.utility.Vector3dVector(normalsByKey[inverse.reshape(-1)])
    return mesh, o3d.io.read_image(str(directory / "Map-COL.jpg"))


def loadModel(name: str):
    datasetName, kind, rotation, color = models[name]
    transform = np.eye(4)
    transform[:3, :3] = np.array(rotation, float)
    if kind == "textured-file":
        mesh, texture = loadTexturedFile(headDir)
        meshes = [mesh]
        model = texture
    elif kind == "mesh":
        dataset = getattr(o3d.data, datasetName)()
        mesh = o3d.io.read_triangle_mesh(dataset.path)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        meshes = [mesh]
        model = None
    else:
        model = o3d.io.read_triangle_model(getattr(o3d.data, datasetName)().path)
        meshes = [info.mesh for info in model.meshes]
    combined = o3d.geometry.TriangleMesh()
    for mesh in meshes:
        combined += mesh
    combined.transform(transform)
    centre = combined.get_axis_aligned_bounding_box().get_center()
    radius = np.linalg.norm(np.asarray(combined.vertices) - centre, axis=1).max()
    # Normalise to a bounding sphere of radius 0.5 at the origin
    normalise = np.diag([0.5 / radius] * 3 + [1.0])
    normalise[:3, 3] = -centre * 0.5 / radius
    full = normalise @ transform
    return model, meshes, full, combined.transform(normalise)


def render(name: str, outputDir: Path, side: int, elevationDegrees: float) -> None:
    model, meshes, transform, reference = loadModel(name)
    renderer = o3d.visualization.rendering.OffscreenRenderer(side, side)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    renderer.scene.scene.set_sun_light([-0.7, -0.4, -0.6], [1.0, 1.0, 1.0], 80000)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.scene.enable_indirect_light(True)
    renderer.scene.scene.set_indirect_light_intensity(12000)
    renderer.scene.view.set_shadowing(False)
    elevation = np.radians(elevationDegrees)
    eye = 2.0 * np.array([np.cos(elevation), 0.0, np.sin(elevation)])
    outputDir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, o3d.geometry.Image):
        # Filament shades this scan with dark blotches, so the textured head is ray-cast and Lambert-shaded here instead
        image = rayCastTextured(meshes[0].transform(transform), np.asarray(model), eye, side)
        o3d.io.write_image(str(outputDir / "image.png"), o3d.geometry.Image(image))
        writeReference(name, outputDir, reference, eye, side)
        return
    if model is not None:
        renderer.scene.add_model(name, model)
        renderer.scene.set_geometry_transform(name, transform)
    else:
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultLit"
        material.base_color = [*models[name][3], 1.0]
        material.base_roughness = 0.6
        mesh = meshes[0]
        mesh.transform(transform)
        renderer.scene.add_geometry(name, mesh, material)
    renderer.setup_camera(40.0, [0, 0, 0], eye.tolist(), [0, 0, 1])
    o3d.io.write_image(str(outputDir / "image.png"), renderer.render_to_image())
    writeReference(name, outputDir, reference, eye, side)


def rayCastTextured(mesh, texture: np.ndarray, eye: np.ndarray, side: int, fovyDegrees: float = 40.0) -> np.ndarray:
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    grid = (np.arange(side) + 0.5 - side / 2) / ((side / 2) / np.tan(np.radians(fovyDegrees) / 2))
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * up
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    hits = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(eye, directions.shape), directions], -1).astype(np.float32)))
    hit = np.isfinite(hits["t_hit"].numpy())
    ids = hits["primitive_ids"].numpy().astype(np.int64)[hit]
    uv = hits["primitive_uvs"].numpy()[hit]
    weights = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
    texcoords = np.einsum("nk,nkd->nd", weights, np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)[ids])
    height, width = texture.shape[:2]
    albedo = texture[np.clip((texcoords[:, 1] * height).astype(int), 0, height - 1), np.clip((texcoords[:, 0] * width).astype(int), 0, width - 1)].astype(np.float64)
    normals = np.einsum("nk,nkd->nd", weights, np.asarray(mesh.vertex_normals)[faces[ids]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals *= -np.sign((normals * directions[hit]).sum(1, keepdims=True))
    light = np.array([0.6, 0.35, 0.7]) / np.linalg.norm([0.6, 0.35, 0.7])
    shade = 0.35 + 0.65 * np.clip(normals @ light, 0, 1)
    image = np.full((side, side, 3), 255.0)
    image[hit] = albedo * shade[:, None]
    return np.clip(image, 0, 255).astype(np.uint8)


def writeReference(name: str, outputDir: Path, reference, eye: np.ndarray, side: int) -> None:
    o3d.io.write_triangle_mesh(str(outputDir / "reference.ply"), reference)
    (outputDir / "camera.json").write_text(json.dumps({"eye": eye.tolist(), "target": [0, 0, 0], "up": [0, 0, 1], "fovyDegrees": 40.0, "side": side, "model": models[name][0]}, indent=1))
    print(f"wrote {outputDir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/single-view-gt"))
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--elevation", type=float, default=10.0)
    parser.add_argument("--models", default=",".join(models))
    args = parser.parse_args()
    for name in args.models.split(","):
        render(name, args.output / name, args.side, args.elevation)
