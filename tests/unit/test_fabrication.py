import numpy as np
import pytest
import trimesh

from yor.core.representation import GeometryBundle, Provenance, Units
from yor.fusion.completion import fillSmallHoles
from yor.reconstruction.export import exportMesh
from yor.reconstruction.fabrication import bustWithFlatBase, cleanMesh, decimate, hollow, makeWatertight, printabilityReport, scaleToUnits


def sphereBundle(subdivisions=3, radius=1.0):
    sphere = trimesh.creation.icosphere(subdivisions, radius)
    bundle = GeometryBundle(sphere.vertices, sphere.faces)
    bundle.fillProvenance(Provenance.MULTIVIEW_ESTIMATED)
    return bundle


def test_printability_requires_calibration():
    bundle = sphereBundle()
    report = printabilityReport(bundle)
    assert report.watertight and report.edgeManifold and not report.selfIntersecting
    assert not report.printReady
    assert any("not calibrated" in issue for issue in report.issues)
    scaleToUnits(bundle, 50.0, Units.MILLIMETER, "fiducial", True)
    calibrated = printabilityReport(bundle)
    assert calibrated.printReady
    assert calibrated.volume == pytest.approx(4 / 3 * np.pi * 50**3, rel=0.02)


def test_open_mesh_detected_and_repaired():
    bundle = sphereBundle()
    keep = bundle.positions[bundle.faces].mean(axis=1)[:, 2] < 0.95
    opened = GeometryBundle(bundle.positions, bundle.faces[keep])
    opened.fillProvenance(Provenance.MULTIVIEW_ESTIMATED)
    report = printabilityReport(opened)
    assert not report.watertight and report.boundaryEdges > 0
    filled, holes = fillSmallHoles(opened)
    assert holes == 1
    assert printabilityReport(filled).watertight
    assert (filled.get("provenance") == Provenance.INTERPOLATED).sum() == 1
    closed = makeWatertight(opened, depth=6)
    assert printabilityReport(closed).watertight


def test_clean_removes_duplicates_and_islands():
    bundle = sphereBundle()
    island = trimesh.creation.icosphere(0, 0.01)
    faces = np.vstack([bundle.faces, bundle.faces[:5], island.faces + bundle.count])
    positions = np.vstack([bundle.positions, island.vertices + 5])
    dirty = GeometryBundle(positions, faces)
    cleaned, stats = cleanMesh(dirty)
    assert stats["removedComponents"] == 1
    assert len(cleaned.faces) == len(bundle.faces)


def test_bust_base_and_hollow():
    bundle = sphereBundle(4)
    scaleToUnits(bundle, 40.0, Units.MILLIMETER, "test", True)
    bust = bustWithFlatBase(bundle, np.array([0, 0, -10.0]), np.array([0, 0, 1.0]))
    assert bust.positions[:, 2].min() == pytest.approx(-10.0, abs=1e-3)
    assert printabilityReport(bust, checkSelfIntersection=False).watertight
    hollowed = hollow(bundle, wallThickness=4.0, voxelSize=1.0)
    solidVolume = trimesh.Trimesh(bundle.positions, bundle.faces).volume
    hollowVolume = trimesh.Trimesh(hollowed.positions, hollowed.faces).volume
    assert 0.2 * solidVolume < hollowVolume < 0.5 * solidVolume


def test_decimate_and_export(tmp_path):
    bundle = sphereBundle(4)
    reduced = decimate(bundle, 500)
    assert len(reduced.faces) <= 500
    assert reduced.get("provenance") is not None
    paths = exportMesh(reduced, tmp_path / "sphere", ["glb", "obj", "ply", "stl", "3mf"])
    for path in paths:
        assert path.exists() and path.stat().st_size > 0
    loaded = trimesh.load(tmp_path / "sphere.stl")
    assert len(loaded.faces) == len(reduced.faces)
