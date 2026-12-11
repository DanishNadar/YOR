import json

import numpy as np
from scipy.spatial.transform import Rotation

from yor.evaluation.experiments import cameraAlignment


# Estimated cameras are a known similarity of the ground truth; names carry the sample index, not the frame index
def test_camera_alignment_recovers_similarity_by_timestamp(tmp_path):
    target = np.array([0.0, -0.2, -0.2])
    frames, estimated = [], {}
    trueRotation, trueScale, trueShift = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix(), 2.5, np.array([1.0, -3.0, 0.5])
    for index in range(0, 90, 3):
        angle = np.radians(index * 1.5)
        eye = np.array([2.5 * np.sin(angle), 0.9, 2.5 * np.cos(angle)])
        frames.append({"index": index, "timestampMs": 1000.0 * index / 30, "eye": eye.tolist(), "target": target.tolist()})
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        worldToCamera = np.stack([right, np.cross(forward, right), forward])
        centre = trueScale * trueRotation @ eye + trueShift
        rotation = worldToCamera @ trueRotation.T
        estimated[f"v0_frame_{index // 3:06d}_{round(1000 * index / 30):09d}ms.jpg"] = {"center": centre.tolist(), "rotation": rotation.tolist()}
    (tmp_path / "truth.json").write_text(json.dumps({"frames": frames}))
    (tmp_path / "estimated.json").write_text(json.dumps(estimated))
    transform, details = cameraAlignment(tmp_path / "estimated.json", tmp_path / "truth.json")
    assert details["cameras"] == 30
    assert abs(details["scale"] - 1 / trueScale) < 1e-6
    assert details["cameraCentreRmse"] < 1e-6
    assert details["meanViewAngleErrorDeg"] < 1e-3
