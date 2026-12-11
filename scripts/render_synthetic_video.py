# Renders synthetic test videos with known geometry and cameras (fixtures for pipeline verification, not real captures)
import argparse
import json
import subprocess
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d


def texturedMesh(mesh: o3d.geometry.TriangleMesh, rng: np.random.Generator, subdivisions: int = 3) -> o3d.geometry.TriangleMesh:
    mesh = mesh.subdivide_midpoint(subdivisions)
    vertices = np.asarray(mesh.vertices)
    # Band-limited random colour texture so SIFT has features at several scales
    colors = np.zeros_like(vertices)
    for frequency in (3.0, 9.0, 27.0, 61.0, 113.0):
        phase = rng.uniform(0, 2 * np.pi, (3, 3))
        direction = rng.normal(size=(3, 3))
        colors += np.sin(vertices @ direction.T * frequency + phase[0]) / frequency**0.3
    colors = (colors - colors.min()) / (np.ptp(colors) + 1e-9)
    # Sharp-edged speckles give corner-like features
    speckle = rng.random(len(vertices)) < 0.08
    colors[speckle] = rng.random((speckle.sum(), 3)) < 0.5
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def buildScene(seed: int) -> dict[str, o3d.geometry.TriangleMesh]:
    rng = np.random.default_rng(seed)
    ground = o3d.geometry.TriangleMesh.create_box(4, 0.02, 4).translate((-2, -0.52, -2))
    boxA = o3d.geometry.TriangleMesh.create_box(0.6, 0.8, 0.5).translate((-0.7, -0.5, -0.3))
    boxB = o3d.geometry.TriangleMesh.create_box(0.4, 0.4, 0.7).translate((0.3, -0.5, 0.1))
    sphere = o3d.geometry.TriangleMesh.create_sphere(0.3, 40).translate((0.1, 0.0, -0.6))
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(0.15, 0.9, 40).rotate(o3d.geometry.get_rotation_matrix_from_xyz((np.pi / 2, 0, 0)), center=(0, 0, 0)).translate((0.8, -0.05, -0.7))
    return {name: texturedMesh(m, rng, 7 if name == "ground" else (5 if "box" in name else 2)) for name, m in {"ground": ground, "boxA": boxA, "boxB": boxB, "sphere": sphere, "cylinder": cylinder}.items()}


def render(outputDir: Path, frames: int, fps: float, width: int, height: int, dynamic: bool, seed: int) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)
    framesDir = outputDir / "frames"
    framesDir.mkdir(exist_ok=True)
    scene = buildScene(seed)
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    mover = o3d.geometry.TriangleMesh.create_sphere(0.18, 30)
    mover = texturedMesh(mover, np.random.default_rng(seed + 1), 2)
    for name, mesh in scene.items():
        renderer.scene.add_geometry(name, mesh, material)
    if dynamic:
        renderer.scene.add_geometry("mover", mover, material)
    renderer.scene.set_background([0.55, 0.6, 0.65, 1.0])
    fovDeg = 60.0
    cameras = []
    for index in range(frames):
        t = index / max(frames - 1, 1)
        angle = np.deg2rad(-60 + 120 * t) if not dynamic else np.deg2rad(-15 + 30 * t)
        eye = np.array([2.6 * np.sin(angle), 0.9 + 0.2 * np.sin(2 * np.pi * t), 2.6 * np.cos(angle)])
        renderer.setup_camera(fovDeg, [0, -0.2, -0.2], eye.tolist(), [0, 1, 0])
        if dynamic:
            position = np.array([-1.2 + 2.4 * t, -0.3 + 0.25 * abs(np.sin(4 * np.pi * t)), 0.6])
            renderer.scene.set_geometry_transform("mover", np.block([[np.eye(3), position[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
        image = np.asarray(renderer.render_to_image())
        o3d.io.write_image(str(framesDir / f"{index:05d}.png"), o3d.geometry.Image(image))
        cameras.append({"index": index, "timestampMs": 1000.0 * index / fps, "eye": eye.tolist(), "target": [0, -0.2, -0.2], "fovYDeg": fovDeg})
    combined = o3d.geometry.TriangleMesh()
    for mesh in scene.values():
        combined += mesh
    o3d.io.write_triangle_mesh(str(outputDir / "reference_static.ply"), combined)
    (outputDir / "cameras.json").write_text(json.dumps({"fps": fps, "width": width, "height": height, "frames": cameras, "dynamic": dynamic, "synthetic": True}, indent=1))
    name = "dynamic.mp4" if dynamic else "orbit.mp4"
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(framesDir / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(outputDir / name)], check=True)
    shutil.rmtree(framesDir)
    print(f"wrote {outputDir / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    render(args.output / ("dynamic" if args.dynamic else "orbit"), args.frames, args.fps, 960, 720, args.dynamic, args.seed)
