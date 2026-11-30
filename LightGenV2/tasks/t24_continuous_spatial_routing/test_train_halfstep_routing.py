from itertools import combinations

import numpy as np

from .train_halfstep_routing import snap_to_corners, swap_in_corner_pair, valid_geometry


def test_snapping_all_legal_halfstep_pairs_keeps_distinct_experts():
    axis=range(0,337,112)
    grid=[(y,x) for y in axis for x in axis]
    pairs=np.array(list(combinations(grid,2)))
    pairs=pairs[np.abs(pairs[:,0]-pairs[:,1]).max(axis=1)>=224]
    assert valid_geometry(pairs)
    assert valid_geometry(snap_to_corners(pairs))


def test_swap_keeps_coarse_pair_and_fine_marginals():
    positions=np.array([[[0,0],[0,224]],[[0,0],[112,336]],[[112,0],[112,224]],[[0,336],[336,0]]])
    swapped,donors=swap_in_corner_pair(positions,37)
    assert valid_geometry(swapped)
    assert np.array_equal(snap_to_corners(positions),snap_to_corners(swapped))
    assert np.array_equal(swapped,positions[donors])
    assert sorted(donors.tolist())==list(range(len(positions)))
    assert np.all(donors[:3]!=np.arange(3)) and donors[3]==3
