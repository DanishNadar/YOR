import zipfile

import numpy as np
import pytest

from yor.core.archive import ArchiveError, extractArchive, validateArchive, writeArchive
from yor.core.representation import GeometryBundle, Provenance, packCovariance, unpackCovariance


def makeBundle(count=10):
    rng = np.random.default_rng(0)
    bundle = GeometryBundle(rng.normal(size=(count, 3)))
    provenance = np.array([Provenance.TRIANGULATED] * (count // 2) + [Provenance.GENERATIVE] * (count - count // 2), dtype=np.uint8)
    bundle.setAttribute("provenance", provenance)
    bundle.setAttribute("confidence", rng.uniform(size=count))
    bundle.setAttribute("uncertainty", rng.uniform(size=count))
    return bundle


def test_save_load_roundtrip(tmp_path):
    bundle = makeBundle()
    bundle.units = "millimeter"
    bundle.metricCalibrated = True
    path = bundle.save(tmp_path / "geometry.npz")
    loaded = GeometryBundle.load(path)
    assert np.allclose(loaded.positions, bundle.positions)
    assert loaded.metricCalibrated and loaded.units == "millimeter"
    assert np.array_equal(loaded.get("provenance"), bundle.get("provenance"))


def test_measured_only_excludes_generative():
    bundle = makeBundle()
    measured = bundle.measuredOnly()
    assert measured.count == 5
    assert set(measured.get("provenance").tolist()) == {int(Provenance.TRIANGULATED)}


def test_uncertainty_independent_of_provenance():
    bundle = makeBundle()
    bundle.setAttribute("uncertainty", np.zeros(bundle.count))
    assert bundle.provenanceHistogram()["GENERATIVE"] == 5


def test_attribute_validation():
    bundle = makeBundle()
    with pytest.raises(ValueError):
        bundle.setAttribute("confidence", np.zeros(3))
    with pytest.raises(KeyError):
        bundle.setAttribute("madeUp", np.zeros(bundle.count))


def test_similarity_transforms_covariance():
    bundle = GeometryBundle(np.zeros((1, 3)))
    full = np.diag([1.0, 4.0, 9.0])[None]
    bundle.setAttribute("covariance", packCovariance(full))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    bundle.applySimilarity(2.0, rotation, np.zeros(3))
    result = unpackCovariance(bundle.get("covariance"))[0]
    assert np.allclose(np.diag(result), [16, 4, 36])


def test_archive_roundtrip_and_tamper_detection(tmp_path):
    source = tmp_path / "project"
    (source / "meshes").mkdir(parents=True)
    (source / "observations/original").mkdir(parents=True)
    (source / "meshes/mesh.ply").write_bytes(b"ply data")
    (source / "observations/original/img.jpg").write_bytes(b"\xff\xd8jpeg")
    archivePath = tmp_path / "project.yor"
    manifest = writeArchive(source, archivePath, "p1", reproducibility={"seed": 3})
    assert {e.category for e in manifest.entries} == {"meshes", "observations/original"}
    extracted = extractArchive(archivePath, tmp_path / "out")
    assert (tmp_path / "out/meshes/mesh.ply").read_bytes() == b"ply data"
    assert extracted.reproducibility == {"seed": 3}
    tampered = tmp_path / "tampered.yor"
    with zipfile.ZipFile(archivePath) as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            dst.writestr(info.filename, b"evil" if info.filename == "meshes/mesh.ply" else data)
    with pytest.raises(ArchiveError, match="checksum"):
        validateArchive(tampered)


def test_archive_rejects_path_traversal(tmp_path):
    evil = tmp_path / "evil.yor"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("manifest.json", '{"projectId":"x","createdAt":"","yorVersion":"0","entries":[{"path":"../escape.txt","sha256":"","size":1,"category":"other"}]}')
        archive.writestr("../escape.txt", "x")
    with pytest.raises(ArchiveError, match="unsafe"):
        extractArchive(evil, tmp_path / "out")
