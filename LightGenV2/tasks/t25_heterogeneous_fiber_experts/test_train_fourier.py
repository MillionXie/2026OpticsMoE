import numpy as np

from .train_fourier import PAIRS, forced_schedule


def test_balanced_train_only_pair_exploration():
    config = dict(exploration_epochs=10,exploration_every_n_images=4)
    routes,counts = forced_schedule(1,3496,config)
    assert counts.sum()==874 and counts.max()-counts.min()<=1
    assert np.all(routes[np.arange(len(routes))%4!=3] == -1)
    assert np.array_equal(routes[[3,7,11,15,19,23]],PAIRS)
    late,counts = forced_schedule(11,3496,config)
    assert np.all(late == -1) and not counts.any()


def test_exploration_rotates_pairs_with_epoch():
    config = dict(exploration_epochs=10,exploration_every_n_images=4)
    routes,counts = forced_schedule(2,24,config)
    assert counts.tolist() == [1]*6
    assert np.array_equal(routes[3::4],np.roll(PAIRS,-1,axis=0))
