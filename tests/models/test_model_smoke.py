from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yor.core.representation import Provenance
from yor.models.registry import availability, getAdapter, modelSpecs, thirdPartyDir

pytestmark = pytest.mark.model


def requireModel(modelId: str) -> None:
    state = availability(modelSpecs[modelId])
    if not state["available"]:
        pytest.skip(f"{modelId} unavailable: {'; '.join(state['blockedReasons'])}")


# Real TripoSR inference on an upstream example image; low marching-cubes resolution keeps CPU runtime short
def test_triposr_produces_labelled_mesh():
    requireModel("triposr")
    from yor.models.adapters.triposr import TripoSrInput

    bundle, info = getAdapter("triposr").run(TripoSrInput(Image.open(thirdPartyDir() / "TripoSR" / "examples" / "chair.png"), resolution=96))
    assert len(bundle.faces) > 500
    provenance = set(np.unique(bundle.get("provenance")).tolist())
    assert int(Provenance.GENERATIVE) in provenance, "unseen surfaces must be labelled generative"
    assert not bundle.metricCalibrated


def test_moge_returns_metric_estimate_marked_uncalibrated():
    requireModel("moge2-vits")
    image = np.asarray(Image.open(thirdPartyDir() / "TripoSR" / "examples" / "chair.png").convert("RGB"))
    scene = getAdapter("moge2-vits").run(image, resolutionLevel=3, maxSide=384)
    assert scene.mask.mean() > 0.2
    assert np.nanmedian(scene.depth) > 0
    assert scene.points.metricCalibrated is False
    assert set(np.unique(scene.points.get("provenance")).tolist()) == {int(Provenance.MONOCULAR_ESTIMATED)}


def test_mediapipe_finds_landmarks_on_face_image():
    requireModel("mediapipe-face")
    facePath = thirdPartyDir() / "TripoSR" / "examples" / "police_woman.png"
    if not facePath.exists():
        pytest.skip("example face image not present")
    observation = getAdapter("mediapipe-face").run(np.asarray(Image.open(facePath).convert("RGB")))
    assert observation is not None
    assert observation.landmarksPx.shape[0] == 478


def test_colmap_adapter_reports_version():
    requireModel("colmap")
    health = getAdapter("colmap").healthcheck()
    assert health["loaded"] and health["version"]
