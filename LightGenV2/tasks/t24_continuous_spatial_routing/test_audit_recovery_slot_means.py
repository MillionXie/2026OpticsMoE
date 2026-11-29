import numpy as np
import pytest
import torch

from LightGenV2.tasks.t24_continuous_spatial_routing.audit_recovery_slot_means import (
    SlotMeanLG, replay, train_mean_displacements,
)
from LightGenV2.tasks.t24_continuous_spatial_routing.corner_offset import CornerOffsetLG
from LightGenV2.tasks.t24_continuous_spatial_routing.report_corner_offset import CORNERS


def test_each_slot_pools_both_ranks_and_missing_slot_falls_back_to_corner():
    slots = np.array([[0, 2], [1, 0], [2, 1]])
    inward = np.array([[[1, 2], [2, 5]], [[3, 7], [4, 8]], [[5, 9], [9, 7]]])
    positions = CORNERS[slots] + np.where(CORNERS[slots] == 0, 1, -1) * inward
    counts, means = train_mean_displacements(slots, positions)
    np.testing.assert_array_equal(counts, [2, 2, 2, 0])
    np.testing.assert_array_equal(means, [[2.5, 5], [6, 7], [3.5, 7], [0, 0]])
    model = SlotMeanLG(means)
    ccd = torch.zeros(1, 518, 518)
    for slot, value in [(3, 2), (1, 1)]:
        y, x = model.router_centers[slot]
        ccd[:, y, x] = value
    positions, _, _ = model.route_from_ccd(ccd)
    np.testing.assert_array_equal(positions.numpy(), [[[254, 254], [6, 247]]])
    with pytest.raises(ValueError, match='TRAIN slot'):
        train_mean_displacements(np.array([[0, 0]]), np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match='TRAIN position'):
        train_mean_displacements(np.array([[0, 1]]), np.array([[[33, 0], [0, 250]]]))


@torch.inference_mode()
def test_locked_static_and_zero_replay_and_mismatched_archive_rejection():
    torch.manual_seed(53)
    fields = torch.rand(2, 224, 224)
    model = CornerOffsetLG('recoverable_offset').eval()
    model.offset_bias.fill_(.125)  # Constant 4 px inward at every selected slot.
    static = SlotMeanLG(np.full((4, 2), 4)).eval()
    static.load_state_dict(model.state_dict(), strict=True)
    assert set(model.state_dict()) == set(static.state_dict())
    archive = {}
    for prefix, forced in [('', False), ('zero_', True)]:
        out = model(fields, force_zero=forced)
        for key in ('positions', 'power', 'router_capture'):
            archive[prefix+key] = out[key].numpy()
        archive[prefix+'scores'] = out['logits'].softmax(1).numpy()
        archive[prefix+'predictions'] = archive[prefix+'scores'].argmax(1)
    rows, errors = replay((model, static), fields, archive, batch=2, device='cpu')
    np.testing.assert_array_equal(rows['static_scores'], archive['scores'])
    np.testing.assert_array_equal(rows['static_positions'], archive['positions'])
    assert errors == {'on': 0., 'zero': 0.}
    static.train_means.zero_()
    rows, _ = replay((model, static), fields, archive, batch=2, device='cpu')
    np.testing.assert_array_equal(rows['static_scores'], archive['zero_scores'])
    np.testing.assert_array_equal(rows['static_positions'], archive['zero_positions'])
    archive['scores'][0, 0] += .01
    with pytest.raises(ValueError, match='prediction/score replay'):
        replay((model, static), fields, archive, batch=2, device='cpu')
