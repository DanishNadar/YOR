from __future__ import annotations

import numpy as np

from yor.core.representation import Provenance

# Named parts of a reconstructed bust, exported as separate objects so modelling tools and slicers can select each one.
# Unseen surface takes the class the colour fill reached (hair, skin, clothing); surface the photo saw squarely takes the
# photo's finer class (eyes, brows, lips); the eyeglasses are the prior's frame vertices.
componentNames = ["skin", "hair", "clothing", "eyes", "eyebrows", "lips", "glasses"]
groupComponents = {0: "hair", 1: "skin", 2: "clothing"}
classComponents = {"eyes": [4, 5], "eyebrows": [6, 7], "lips": [10, 11, 12]}


def vertexComponents(positions: np.ndarray, faces: np.ndarray, provenance: np.ndarray | None, camera, classes: np.ndarray | None, fillGroups: np.ndarray, frameVertices: np.ndarray | None, minFacing: float = 0.3) -> np.ndarray:
    labels = np.array([componentNames.index(groupComponents[int(g)]) for g in range(3)])[fillGroups.astype(int)]
    if classes is not None:
        from yor.reconstruction.texture import smoothVertexNormals

        x, y, _ = camera.project(positions)
        inside = np.isfinite(x) & np.isfinite(y)
        height, width = classes.shape
        photoClass = classes[np.clip(np.round(np.nan_to_num(y) - 0.5).astype(int), 0, height - 1), np.clip(np.round(np.nan_to_num(x) - 0.5).astype(int), 0, width - 1)]
        seen = inside if provenance is None else inside & (provenance == int(Provenance.MONOCULAR_ESTIMATED))
        toCamera = camera.position - positions
        facing = (smoothVertexNormals(positions, faces) * toCamera).sum(1) / np.linalg.norm(toCamera, axis=1)
        for name, ids in classComponents.items():
            labels[seen & (facing > minFacing) & np.isin(photoClass, ids)] = componentNames.index(name)
    if frameVertices is not None:
        labels[frameVertices.astype(bool)] = componentNames.index("glasses")
    return labels.astype(np.uint8)


# Labels for another mesh on the same surface (a subdivided, relief-moved or closed variant): nearest coarse vertex's label
def transferComponents(labels: np.ndarray, coarsePositions: np.ndarray, positions: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return labels[cKDTree(coarsePositions).query(positions)[1]]


# One label per face: the label two or three of its corners share, else its first corner's
def faceComponents(vertexLabels: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = vertexLabels[faces]
    return np.where(corners[:, 1] == corners[:, 2], corners[:, 1], corners[:, 0])
