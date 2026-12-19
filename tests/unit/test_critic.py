import numpy as np
import trimesh

from yor.evaluation.critic import discriminate
from yor.reconstruction.glasses import tubeMesh


def test_discriminator_is_at_chance_on_one_distribution_and_wins_on_a_shifted_one():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(300, 11))
    same, _ = discriminate(real, rng.normal(size=(300, 11)))
    shifted, probability = discriminate(real, rng.normal(size=(300, 11)) + 1.0)
    assert abs(same - 0.5) < 0.1
    assert shifted > 0.95
    assert probability.mean() > 0.8


def test_temple_tube_is_closed():
    path = np.stack([np.linspace(0, 1, 12), 0.1 * np.sin(np.linspace(0, 3, 12)), np.zeros(12)], axis=1)
    vertices, faces = tubeMesh(path, 0.02)
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    assert mesh.is_watertight
    assert abs(mesh.volume) > 0.9 * np.pi * 0.02 ** 2 * 1.0 * 0.95
