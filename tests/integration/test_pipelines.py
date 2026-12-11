import json
from pathlib import Path

import numpy as np
import pytest

from yor.core.representation import GeometryBundle, Provenance
from yor.pipeline.context import JobContext
from yor.pipeline.modes import runPipeline
from yor.pipeline.profiles import resolveConfig

repoRoot = Path(__file__).resolve().parents[2]
orbitVideo = repoRoot / "data" / "synthetic" / "orbit" / "orbit.mp4"
dynamicVideo = repoRoot / "data" / "synthetic" / "dynamic" / "dynamic.mp4"
needsOrbit = pytest.mark.skipif(not orbitVideo.exists(), reason="run scripts/render_synthetic_video.py first")
needsDynamic = pytest.mark.skipif(not dynamicVideo.exists(), reason="run scripts/render_synthetic_video.py first")


# End-to-end video mode on a rendered orbit with known geometry: sampling, keyframes, SfM, dense fusion, export
@pytest.mark.integration
@needsOrbit
def test_video_pipeline_reconstructs_orbit(tmp_path):
    config = resolveConfig("fast", "visual", {"video": {"strategy": "interval", "intervalMs": 100.0}})
    context = JobContext(tmp_path / "run", "video-test", config)
    summary = runPipeline("video", [orbitVideo], context)
    extraction = json.loads((tmp_path / "run" / "observations" / "extraction_video0.json").read_text())
    timestamps = [frame["timestampMs"] for frame in extraction["frames"]]
    assert len(timestamps) == len(set(timestamps)), "a source frame was emitted twice"
    assert summary["result"]["sfm"]["registeredImages"] >= 6
    assert summary["result"]["sfm"]["meanReprojectionErrorPx"] < 1.5
    mesh = GeometryBundle.load(next((tmp_path / "run" / "meshes").glob("*_optimized.npz")))
    assert mesh.faces is not None and len(mesh.faces) > 1000
    assert set(np.unique(mesh.get("provenance")).tolist()) <= {int(p) for p in Provenance}
    assert (tmp_path / "run" / "meshes" / "reconstruction.glb").exists()


# Dynamic mode (MoGe-2 inference): per-frame geometry plus a motion mask that flags the moving object but not the static background
@pytest.mark.integration
@pytest.mark.model
@needsDynamic
def test_dynamic_pipeline_segments_motion(tmp_path):
    config = resolveConfig("fast", "dynamic", {"dynamic": {"intervalMs": 400.0, "maxLongSide": 320}})
    context = JobContext(tmp_path / "run", "dynamic-test", config)
    runPipeline("dynamic", [dynamicVideo], context)
    summary = json.loads((tmp_path / "run" / "dynamic" / "dynamic_summary.json").read_text())
    assert len(summary["frames"]) >= 4
    moving = [frame["dynamicFraction"] for frame in summary["frames"][1:]]
    assert max(moving) > 0.005, "no motion detected although the sphere moves"
    assert max(moving) < 0.5, "most of the static scene was labelled dynamic"
    sequence = np.load(tmp_path / "run" / "dynamic" / "geometry_sequence.npz")
    assert len(sequence.files) > 0
