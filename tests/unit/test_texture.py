import json

import numpy as np
import pytest
import trimesh

from yor.core.representation import GeometryBundle, Provenance
from yor.reconstruction.export import exportMesh
from yor.reconstruction.texture import PhotoCamera, bakeTexture

pytest.importorskip("xatlas")


# Unit sphere seen from +x by TripoSR's camera; the photo is split left/right so projection errors show up as colour swaps
def sphereScene(side: int = 256):
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    photo = np.zeros((side, side, 3), np.uint8)
    photo[:, : side // 2] = (200, 40, 40)
    photo[:, side // 2 :] = (40, 40, 200)
    camera = PhotoCamera(photo, np.ones((side, side), bool), np.array([1.9, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 40.0)
    facing = sphere.vertices[:, 0] > 0.2
    provenance = np.where(facing, int(Provenance.MONOCULAR_ESTIMATED), int(Provenance.GENERATIVE)).astype(np.uint8)
    colors = np.full((len(sphere.vertices), 3), 120, np.uint8)
    return sphere, photo, camera, provenance, colors


def test_baked_texture_projects_photo_with_image_right_as_plus_y():
    sphere, _, camera, provenance, colors = sphereScene()
    baked = bakeTexture(np.asarray(sphere.vertices), np.asarray(sphere.faces), colors, provenance, camera, 256)
    assert np.allclose(sphere.vertices[baked.vertexMap[baked.faces]], sphere.vertices[sphere.faces])
    corners = sphere.vertices[baked.vertexMap]
    size = baked.image.shape[0]
    texel = lambda uv: baked.image[int((1 - uv[1]) * size), int(uv[0] * size)].astype(int)
    # Vertices straight in front of the camera, on its right (+y) and left (-y)
    right = np.argmax(corners[:, 1] - 2 * np.abs(corners[:, 2]) + corners[:, 0])
    left = np.argmax(-corners[:, 1] - 2 * np.abs(corners[:, 2]) + corners[:, 0])
    assert texel(baked.uvs[right])[2] > 150 and texel(baked.uvs[right])[0] < 90
    assert texel(baked.uvs[left])[0] > 150 and texel(baked.uvs[left])[2] < 90
    # The far side is never seen, so it keeps the model colour after the fitted tone mapping
    back = np.argmin(corners[:, 0])
    expected = np.clip(120 * np.array(baked.toneGain) + np.array(baked.toneOffset), 0, 255)
    assert np.abs(texel(baked.uvs[back]) - expected).max() < 3
    assert 0.1 < baked.photoFraction < 0.6


def test_textured_glb_keeps_attributes_and_texture(tmp_path):
    sphere, _, camera, provenance, colors = sphereScene()
    bundle = GeometryBundle(np.asarray(sphere.vertices), np.asarray(sphere.faces), coordinateFrame="triposr-object")
    bundle.setAttribute("colors", colors)
    bundle.setAttribute("provenance", provenance)
    bundle.setAttribute("confidence", np.where(provenance == int(Provenance.MONOCULAR_ESTIMATED), 0.5, 0.15))
    baked = bakeTexture(bundle.positions, bundle.faces, colors, provenance, camera, 256)
    exportMesh(bundle, tmp_path / "object", ["glb", "ply"], baked)
    data = (tmp_path / "object.glb").read_bytes()
    document = json.loads(data[20 : 20 + int.from_bytes(data[12:16], "little")])
    attributes = document["meshes"][0]["primitives"][0]["attributes"]
    assert {"TEXCOORD_0", "_provenance", "_confidence", "_color"} <= set(attributes)
    assert document["images"] and document["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    loaded = next(iter(trimesh.load(tmp_path / "object.glb", force="scene").geometry.values()))
    assert len(loaded.faces) == len(sphere.faces)
    # PLY stays untextured with per-vertex colours
    assert len(trimesh.load(tmp_path / "object.ply").vertices) == len(sphere.vertices)


def test_random_phase_tile_keeps_energy_and_tiles_without_a_seam():
    from yor.reconstruction.texture import randomPhaseTile

    rng = np.random.default_rng(0)
    # Vertical strands: rows vary, columns barely
    patch = np.repeat(rng.normal(0, 10, (1, 64, 3)), 64, axis=0).astype(np.float32) + rng.normal(0, 1, (64, 64, 3)).astype(np.float32)
    tile = randomPhaseTile(patch)
    assert abs(np.sqrt((tile ** 2).mean()) - np.sqrt(((patch - patch.mean((0, 1))) ** 2).mean())) < 0.5
    # Strands stay vertical: changes along a column are much smaller than across a row
    assert np.abs(np.diff(tile, axis=0)).mean() < 0.5 * np.abs(np.diff(tile, axis=1)).mean()
    # Periodic: the wrap from last to first column is no larger than an ordinary step
    assert np.abs(tile[:, -1] - tile[:, 0]).mean() < 1.5 * np.abs(np.diff(tile, axis=1)).mean()


def test_uv_slivers_still_own_a_texel():
    from yor.reconstruction.texture import rasterizeFaces

    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.5001, 0.5], [0.5, 0.5001]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    ids = rasterizeFaces(uvs, faces, 32)
    assert (ids == 1).any() and (ids == 0).sum() > 100


def test_parts_export_writes_one_named_object_per_component(tmp_path):
    from yor.reconstruction.components import componentNames
    from yor.reconstruction.export import exportComponents

    sphere, _, camera, provenance, colors = sphereScene()
    bundle = GeometryBundle(np.asarray(sphere.vertices), np.asarray(sphere.faces), coordinateFrame="triposr-object")
    bundle.setAttribute("colors", colors)
    baked = bakeTexture(bundle.positions, bundle.faces, colors, provenance, camera, 256)
    labels = np.where(bundle.positions[:, 2] > 0.2, componentNames.index("hair"), componentNames.index("skin")).astype(np.uint8)
    paths = exportComponents(bundle, labels, componentNames, tmp_path / "object", baked)
    assert {p.name for p in paths} >= {"object_parts.glb", "object_parts.obj", "object_parts.3mf"}
    scene = trimesh.load(tmp_path / "object_parts.glb", force="scene")
    assert set(scene.geometry) == {"hair", "skin"}
    assert sum(len(g.faces) for g in scene.geometry.values()) == len(sphere.faces)
    assert {"hair", "skin"} <= set(trimesh.load(tmp_path / "object_parts.3mf", force="scene").geometry)
