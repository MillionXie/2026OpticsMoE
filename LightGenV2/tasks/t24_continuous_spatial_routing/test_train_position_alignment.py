import numpy as np
import torch

from .train_position_alignment import geometry, relocate, schedule


def test_probe_keeps_slots_and_gate_powers():
    corners = torch.tensor([[[0., 254.], [254., 0.]], [[254., 254.], [0., 254.]]])
    expected_power = torch.tensor([[.75, .25], [.2, .8]])
    route = dict(corners=corners, positions=corners, slots=torch.tensor([[1, 2], [3, 1]]),
                 power=expected_power, router_capture=torch.tensor([3., 4.]))
    coords, powers, captures = relocate(route, slice(None), 8, 'cpu')
    assert torch.equal(coords[0], torch.tensor([[8., 246.], [246., 8.]]))
    assert torch.equal(coords[1], torch.tensor([[246., 246.], [8., 246.]]))
    assert torch.equal(expected_power, powers)
    assert torch.equal(captures, route['router_capture'])
    assert geometry({'test': route}, [0, 3, 8]) == {'test': {'0': 254., '3': 248., '8': 238.}}


def test_paired_jitter_replays_from_seed_and_rng_state():
    cfg = dict(jitter_max_px_per_axis=4., jitter_probability=.5)
    a = np.random.default_rng(37)
    b = np.random.default_rng(37)
    for _ in range(3):
        order_a, shifts_a, moved_a = schedule(a, 200, cfg)
        order_b, shifts_b, moved_b = schedule(b, 200, cfg)
        np.testing.assert_array_equal(order_a, order_b)
        np.testing.assert_array_equal(shifts_a, shifts_b)
        assert moved_a == moved_b == np.count_nonzero(shifts_a.any(axis=(1, 2)))
        assert 0 < moved_a < 200 and np.max(shifts_a) <= 4.
