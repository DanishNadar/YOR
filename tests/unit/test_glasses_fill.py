import numpy as np
import scipy.sparse as sparse

from yor.reconstruction.glasses import otsuThreshold, protrusion, splitFrameImages
from yor.reconstruction.texture import harmonicFill


def test_otsu_splits_bimodal_values():
    values = np.concatenate([np.full(500, 20.0), np.full(500, 200.0)])
    assert 20 <= otsuThreshold(values) < 200


def test_protrusion_finds_thin_near_strip_but_not_silhouettes():
    distance = np.full((80, 80), 2.0)
    hit = np.zeros((80, 80), bool)
    hit[10:70, 10:70] = True
    distance[38:42, 10:70] = 1.9
    proud = protrusion(distance, hit, 15)
    assert proud[40, 40] > 0.09
    assert np.abs(proud[20, 40]) < 1e-6
    # Edges of the object against the background are not proud
    assert proud[20, 10] < 1e-6 and proud[20, 69] < 1e-6 and proud[10, 40] < 1e-6


def test_harmonic_fill_is_linear_on_a_chain():
    count = 11
    edges = np.array([[i, i + 1] for i in range(count - 1)])
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()
    adjacency = adjacency + adjacency.T
    laplacian = (sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency).tocsr()
    values = np.zeros((count, 1))
    values[-1] = 10.0
    anchors = np.zeros(count, bool)
    anchors[[0, -1]] = True
    filled = harmonicFill(laplacian, values, anchors)
    assert np.allclose(filled[:, 0], np.arange(count), atol=1e-3)


def test_split_frame_paints_frame_out_and_gives_frame_colour_nearby():
    image = np.full((60, 60, 3), 180, np.uint8)
    frame = np.zeros((60, 60), bool)
    frame[28:33, 5:55] = True
    image[frame] = [10, 20, 30]
    removed, frameColour = splitFrameImages(image, frame)
    assert np.abs(removed[30, 30].astype(int) - 180).max() < 25
    assert np.abs(frameColour[10, 30].astype(int) - [10, 20, 30]).max() == 0
