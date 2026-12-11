# Verification run: CPU dense stereo + TSDF on the SceauxCastle SfM model
import sys
from pathlib import Path

import pycolmap
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yor.reconstruction.dense import DenseConfig, denseReconstruct  # noqa: E402
from yor.reconstruction.sfm import reconstructionToResult  # noqa: E402

modelPath = Path("data/work/sceaux_sfm/sparse/best")
imageDir = Path("data/datasets/SceauxCastle/images")
reconstruction = pycolmap.Reconstruction(modelPath)
names = sorted(p.name for p in imageDir.glob("*.JPG"))
result = reconstructionToResult(reconstruction, names, 0, "exhaustive", modelPath)
params = {image.name: list(reconstruction.cameras[image.camera_id].params) for image in reconstruction.images.values()}
mesh, stats = denseReconstruct(result, imageDir, Path("data/work/sceaux_dense"), DenseConfig(workingWidth=800, voxelCount=200), params)
print(mesh.summary())
for name, view in stats["views"].items():
    print(name, view)
trimesh.Trimesh(mesh.positions, mesh.faces, vertex_colors=mesh.get("colors")).export("data/work/sceaux_dense/mesh.ply")
