import numpy as np
import pytest
import trimesh

from yor.core.representation import GeometryBundle
from yor.models.adapters.triposg import decodeOccupancy
from yor.models.adapters.triposr import inputCameraPosition, inputFovyDegrees
from yor.reconstruction.shapePrior import alignShapePrior, applyTransform, articulateHead, axisRotations, chamfer, distanceMapPoints, refineToSilhouette, rotationFromAngles, splatSilhouette
from yor.reconstruction.texture import PhotoCamera

up = np.array([0.0, 0.0, 1.0])


def camera(side: int) -> PhotoCamera:
    return PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), inputCameraPosition, up, inputFovyDegrees)


# An asymmetric figure so every axis convention gives a different fit: a body box, an offset "head" box and a nose
def figure() -> trimesh.Trimesh:
    body = trimesh.creation.box((0.3, 0.6, 0.4))
    head = trimesh.creation.box((0.2, 0.2, 0.25))
    head.apply_translation((0.0, 0.08, 0.33))
    nose = trimesh.creation.box((0.12, 0.05, 0.05))
    nose.apply_translation((0.14, 0.08, 0.33))
    return trimesh.util.concatenate([body, head, nose])


def test_axis_rotations_are_the_24_proper_rotations():
    rotations = axisRotations()
    assert len(rotations) == 24
    assert len({tuple(r.round().astype(int).ravel()) for r in rotations}) == 24
    for rotation in rotations:
        assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.linalg.det(rotation) == pytest.approx(1.0)


def test_align_shape_prior_recovers_another_generators_frame():
    reference = figure()
    # The "prior" is the same shape in a y-up, half-scale, shifted frame
    convention = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    prior = GeometryBundle(0.5 * np.asarray(reference.vertices) @ convention.T + np.array([0.3, -0.2, 0.1]), np.asarray(reference.faces))
    transform, info = alignShapePrior(prior, GeometryBundle(np.asarray(reference.vertices), np.asarray(reference.faces)), samples=6000)
    assert info["scale"] == pytest.approx(2.0, rel=0.02)
    assert chamfer(applyTransform(prior.positions, transform), np.asarray(reference.vertices)) < 0.01


def test_coarse_to_fine_decoding_matches_dense_sign_and_saves_queries():
    torch = pytest.importorskip("torch")

    # Occupancy logits of a sphere of radius 0.5, positive inside, as TripoSG's decoder reports them
    def decode(points):
        return (0.5 - torch.linalg.norm(points[0], dim=-1)) * 20.0

    field, queried = decodeOccupancy(decode, coarseDepth=4, finalDepth=6)
    assert field.shape == (65, 65, 65)
    axis = np.linspace(-1.005, 1.005, 65)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    exact = 0.5 - np.linalg.norm(grid, axis=-1)
    assert ((field > 0) == (exact > 0)).mean() > 0.999
    assert queried < 65 ** 3


def test_silhouette_refinement_undoes_a_small_misplacement():
    side = 192
    view = camera(side)
    shape = figure()
    target = splatSilhouette(np.asarray(trimesh.sample.sample_surface(shape, 200000, seed=1)[0]), view, side)
    centre = shape.vertices.mean(axis=0)
    moved = centre + 0.9 * (np.asarray(shape.vertices) - centre) @ rotationFromAngles(np.radians([0.0, 0.0, 6.0])).T + np.array([0.0, 0.03, -0.02])
    placed, info = refineToSilhouette(moved, np.asarray(shape.faces), view, target, side)
    assert info["iouAfter"] > info["iouBefore"] and info["iouAfter"] > 0.95


def test_head_articulation_moves_the_head_onto_landmarks_and_keeps_the_body():
    side = 384
    view = camera(side)
    body = trimesh.creation.box((0.3, 0.6, 0.4))
    head = trimesh.creation.icosphere(subdivisions=4, radius=0.15)
    head.apply_translation((0.0, 0.0, 0.42))
    shape = trimesh.util.concatenate([body, head])
    positions, faces = np.asarray(shape.vertices), np.asarray(shape.faces)
    _, _, _, distance = view.cast(positions, faces, side)
    # Synthetic "landmarks": pixels on the visible face of the sphere, and where they appear after a known head turn
    x, y, _ = view.project(head.vertices[head.vertices[:, 0] > 0.08])
    pixels = np.stack([x, y], axis=1)
    order = np.argsort(pixels[:, 0] + 1000 * pixels[:, 1])[:: max(1, len(pixels) // 60)]
    renderLandmarks = pixels[order]
    surface, _ = distanceMapPoints(np.nan_to_num(distance), view)
    anchors = surface[np.clip(renderLandmarks[:, 1].round().astype(int), 0, side - 1), np.clip(renderLandmarks[:, 0].round().astype(int), 0, side - 1)]
    pivot = anchors.mean(axis=0)
    turned = pivot + (anchors - pivot) @ rotationFromAngles(np.radians([0.0, 8.0, 5.0])).T
    tx, ty, _ = view.project(turned)
    photoLandmarks = np.stack([tx, ty], axis=1)
    ids = list(range(len(renderLandmarks)))
    moved, info = articulateHead(positions, view, distance, renderLandmarks, photoLandmarks, ids)
    assert info["meanErrorPxAfter"] < 0.25 * info["meanErrorPxBefore"]
    lowBody = positions[:, 2] < 0.0
    assert np.allclose(moved[lowBody], positions[lowBody])
