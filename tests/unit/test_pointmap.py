import numpy as np

from yor.core.cameras import Intrinsics
from yor.core.representation import GeometryBundle, Provenance
from yor.reconstruction.export import viewOrientation
from yor.reconstruction.pointmap import concatenateMeshes, gridMeshFromPointMap, occludedBackgroundLayer


def pointMapScene(depth: np.ndarray) -> tuple[GeometryBundle, Intrinsics, np.ndarray]:
    height, width = depth.shape
    intrinsics = Intrinsics(200.0, 200.0, width / 2, height / 2, width, height)
    v, u = np.mgrid[0:height, 0:width]
    rays = np.stack([(u + 0.5 - intrinsics.cx) / intrinsics.fx, (v + 0.5 - intrinsics.cy) / intrinsics.fy, np.ones_like(depth)], -1)
    mask = np.ones_like(depth, bool)
    points = GeometryBundle((rays * depth[..., None])[mask], coordinateFrame="camera-opencv")
    points.setAttribute("colors", np.full((mask.sum(), 3), 128, np.uint8))
    points.fillProvenance(Provenance.MONOCULAR_ESTIMATED)
    return points, intrinsics, mask


def test_occluder_gets_interpolated_background_layer():
    # Floor receding with height, plus a box standing 1 m in front of it
    v = np.arange(120)[:, None] * np.ones((1, 160))
    depth = (4.0 - 2.0 * v / 120).astype(np.float32)
    depth[30:90, 50:110] = 1.5
    points, intrinsics, mask = pointMapScene(depth)
    visible = gridMeshFromPointMap(depth, points, mask)
    layer = occludedBackgroundLayer(depth, mask, np.zeros((120, 160, 3), np.uint8), intrinsics, visible)
    assert layer is not None
    assert (layer.get("provenance") == int(Provenance.INTERPOLATED)).all()
    # The hidden floor continues the ramp, so its depth behind the box lies between the floor values above and below it
    hiddenDepth = layer.positions[:, 2]
    assert hiddenDepth.min() > 1.5 * 1.04 and hiddenDepth.max() <= 4.0 + 1e-3
    combined = concatenateMeshes(visible, layer, {})
    assert combined.count == visible.count + layer.count
    assert set(np.unique(combined.get("provenance"))) == {int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.INTERPOLATED)}


def test_smooth_bulge_is_not_an_occluder():
    v, u = np.mgrid[0:120, 0:160]
    depth = (3.0 - 0.8 * np.exp(-((u - 80) ** 2 + (v - 60) ** 2) / (2 * 30.0**2))).astype(np.float32)
    points, intrinsics, mask = pointMapScene(depth)
    visible = gridMeshFromPointMap(depth, points, mask)
    assert occludedBackgroundLayer(depth, mask, np.zeros((120, 160, 3), np.uint8), intrinsics, visible) is None


def test_view_orientation_is_a_proper_rotation_to_y_up():
    bundle = GeometryBundle(np.zeros((3, 3)), np.array([[0, 1, 2]]), coordinateFrame="camera-opencv")
    view = viewOrientation(bundle)
    rotation = np.array(view["rotation"])
    assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1.0)
    # OpenCV "down" becomes -y and the camera's viewing direction becomes -z
    assert np.allclose(rotation @ [0, 1, 0], [0, -1, 0]) and np.allclose(rotation @ [0, 0, 1], [0, 0, -1])
    assert view["origin"] == [0.0, 0.0, 0.0]
    assert viewOrientation(GeometryBundle(np.zeros((3, 3)), coordinateFrame="unknown")) is None
