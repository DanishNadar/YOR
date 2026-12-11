# Renders a quick multi-view point preview of a mesh for visual verification
import sys

import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

mesh = trimesh.load(sys.argv[1], force="mesh")
points, faceIndex = trimesh.sample.sample_surface(mesh, 40000, seed=0)
colors = np.asarray(mesh.visual.vertex_colors)[mesh.faces[faceIndex, 0], :3] / 255.0 if mesh.visual.kind == "vertex" else "gray"
figure = plt.figure(figsize=(12, 4))
for i, (elevation, azimuth) in enumerate([(0, 0), (0, 90), (30, 200)]):
    axis = figure.add_subplot(1, 3, i + 1, projection="3d")
    axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=0.5)
    axis.view_init(elevation, azimuth)
    axis.set_box_aspect(np.ptp(points, axis=0))
    axis.axis("off")
figure.savefig(sys.argv[2], dpi=80, bbox_inches="tight")
