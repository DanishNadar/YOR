# Single-image inputs with 3D ground truth from Open3D samples: Stanford Armadillo and Bunny, Khronos DamagedHelmet (CC-BY 4.0), Suzanne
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
}


def loadModel(name: str):
    datasetName, kind, rotation, color = models[name]
    dataset = getattr(o3d.data, datasetName)()
    transform = np.eye(4)
    transform[:3, :3] = np.array(rotation, float)
    if kind == "mesh":
        mesh = o3d.io.read_triangle_mesh(dataset.path)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        meshes = [mesh]
        model = None
    else:
        model = o3d.io.read_triangle_model(dataset.path)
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
    elevation = np.radians(elevationDegrees)
    eye = 2.0 * np.array([np.cos(elevation), 0.0, np.sin(elevation)])
    renderer.setup_camera(40.0, [0, 0, 0], eye.tolist(), [0, 0, 1])
    image = renderer.render_to_image()
    outputDir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_image(str(outputDir / "image.png"), image)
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
