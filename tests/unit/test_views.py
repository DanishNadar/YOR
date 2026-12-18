import numpy as np
import trimesh

from yor.evaluation.views import alignToReference, compareNormalViews, renderNormals, ringEyes, ringNormalErrors


def ellipsoid():
    mesh = trimesh.creation.icosphere(subdivisions=4)
    return np.asarray(mesh.vertices) * [0.3, 0.2, 0.4], np.asarray(mesh.faces)


def test_ring_eyes_start_at_input_and_keep_distance():
    eye = np.array([2.0, 0.0, 0.3])
    eyes = ringEyes(eye, np.zeros(3), np.array([0, 0, 1.0]), [0, 90, 180], [0.0])
    assert np.allclose(eyes[0][2], [np.hypot(2.0, 0.3), 0, 0], atol=1e-9)
    assert np.allclose(eyes[1][2], [0, np.hypot(2.0, 0.3), 0], atol=1e-9)
    assert all(np.isclose(np.linalg.norm(e), np.hypot(2.0, 0.3)) for _, _, e in eyes)


def test_rendered_normals_face_camera_and_match_sphere():
    positions, faces = trimesh.creation.icosphere(subdivisions=5).vertices, trimesh.creation.icosphere(subdivisions=5).faces
    positions = np.asarray(positions) * 0.4
    eye = np.array([2.0, 0, 0])
    hit, normals = renderNormals(positions, np.asarray(faces), eye, np.zeros(3), np.array([0, 0, 1.0]), 96, 40.0)
    assert hit.sum() > 500
    assert (normals[hit] @ (eye / 2.0) > -1e-6).all()
    assert normals[48, 48][0] > 0.99


def test_identical_meshes_score_zero_and_flat_mesh_scores_badly_on_the_side():
    positions, faces = ellipsoid()
    rows = ringNormalErrors(positions, faces, positions, faces, np.array([2.0, 0, 0]), np.zeros(3), np.array([0, 0, 1.0]), [0, 90, 180], [0.0], side=96)
    assert all(row["meanAngleDeg"] < 1 and row["silhouetteIou"] > 0.99 for row in rows)
    flat = positions * [0.15, 1, 1]
    flatRows = ringNormalErrors(flat, faces, positions, faces, np.array([2.0, 0, 0]), np.zeros(3), np.array([0, 0, 1.0]), [0, 90], [0.0], side=96)
    assert flatRows[1]["silhouetteIou"] < 0.6 and flatRows[0]["silhouetteIou"] > 0.95


def test_alignment_recovers_similarity():
    positions, faces = ellipsoid()
    angle = np.radians(12)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = (positions @ rotation.T) * 2.5 + [0.3, -0.1, 0.2]
    transform, fitness = alignToReference(moved, faces, positions, faces)
    back = moved @ transform[:3, :3].T + transform[:3, 3]
    assert fitness > 0.95
    assert np.abs(back - positions).max() < 0.02


def test_compare_views_handles_no_overlap():
    empty = np.zeros((4, 4), bool)
    assert compareNormalViews(empty, np.zeros((4, 4, 3)), empty, np.zeros((4, 4, 3)))["silhouetteIou"] == 0.0
