import numpy as np
import pytest
import trimesh

from yor.core.representation import GeometryBundle, Provenance
from yor.reconstruction.relief import reliefField, robustAffine, subdivideMidpoint


def test_midpoint_subdivision_quadruples_faces_and_keeps_unobserved_labels():
    sphere = trimesh.creation.icosphere(subdivisions=1)
    bundle = GeometryBundle(np.asarray(sphere.vertices), np.asarray(sphere.faces))
    provenance = np.where(sphere.vertices[:, 0] > 0, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.GENERATIVE)).astype(np.uint8)
    bundle.setAttribute("provenance", provenance)
    bundle.setAttribute("confidence", np.where(sphere.vertices[:, 0] > 0, 0.5, 0.15))
    finer = subdivideMidpoint(bundle)
    assert len(finer.faces) == 4 * len(sphere.faces)
    assert finer.count == len(sphere.vertices) + len(sphere.edges_unique)
    assert trimesh.Trimesh(finer.positions, finer.faces, process=False).is_watertight
    # A midpoint between a seen and an unseen vertex is not claimed as seen
    edges = np.unique(np.sort(np.asarray(sphere.edges), axis=1), axis=0)
    mixed = provenance[edges[:, 0]] != provenance[edges[:, 1]]
    middle = finer.get("provenance")[len(sphere.vertices) :]
    assert mixed.any() and (middle[np.isin(np.arange(len(edges)), np.nonzero(mixed)[0])] == int(Provenance.GENERATIVE)).all()


def test_robust_affine_ignores_outliers():
    rng = np.random.default_rng(0)
    source = rng.uniform(1, 2, 2000)
    target = 0.7 * source + 0.3
    target[:100] += rng.uniform(1, 3, 100)
    a, b, keep = robustAffine(source, target)
    assert a == pytest.approx(0.7, abs=1e-6) and b == pytest.approx(0.3, abs=1e-6)
    assert not keep[:100].any()


def test_relief_field_keeps_model_shape_and_takes_photo_detail():
    side = 256
    y, x = np.mgrid[0:side, 0:side] / side
    model = 2.0 + 0.3 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)
    bumps = 0.004 * np.sin(2 * np.pi * x * 24) * np.sin(2 * np.pi * y * 24)
    # Photo depth is an affine copy of the true surface (smooth shape + detail), in different units
    photo = 3.0 * (model + bumps) - 1.0
    foreground = np.zeros((side, side), bool)
    foreground[20:-20, 20:-20] = True
    change, weight, stats = reliefField(model, photo, foreground, bandFraction=0.02)
    assert stats["applied"] and stats["scale"] == pytest.approx(1 / 3, rel=0.05)
    interior = weight > 0.99
    assert interior.sum() > 0.5 * foreground.sum()
    assert np.corrcoef(change[interior], bumps[interior])[0, 1] > 0.9
    assert np.abs(change[interior] - bumps[interior]).mean() < 0.3 * np.abs(bumps[interior]).mean()


def test_prepared_frame_matches_upstream_crop():
    import sys
    from pathlib import Path

    from PIL import Image

    from yor.models.adapters.triposr import preparedFrame

    source = Path(__file__).resolve().parents[2] / "third_party" / "TripoSR"
    if not (source / "tsr").exists():
        pytest.skip("TripoSR sources not installed")
    sys.path.insert(0, str(source))
    from tsr.utils import resize_foreground

    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (300, 500, 4)).astype(np.uint8)
    image[..., 3] = 0
    image[40:200, 120:260, 3] = 255
    prepared = np.asarray(resize_foreground(Image.fromarray(image), 0.85))
    frame = preparedFrame(image[..., 3], 0.85)
    rows, columns = np.nonzero(prepared[..., 3] > 0)
    assert list(prepared.shape[:2]) == frame["size"]
    assert np.array_equal(prepared[rows, columns, :3], image[rows + frame["offsetY"], columns + frame["offsetX"], :3])


def test_detail_generator_trains_and_keeps_shape():
    pytest.importorskip("torch")
    from yor.reconstruction.synthesis import applyGenerator, trainGenerator

    rng = np.random.default_rng(0)
    target = rng.uniform(0, 255, (96, 96, 3)).astype(np.float32)
    source = np.full_like(target, 128.0)
    region = np.ones((96, 96), bool)
    generator, history = trainGenerator(source, target, region, {"iterations": 3, "batch": 2, "crop": 32, "width": 8, "blocks": 1}, seed=0)
    output = applyGenerator(generator, source, seed=1)
    assert output.shape == source.shape and len(history) >= 1 and np.isfinite(output).all()
