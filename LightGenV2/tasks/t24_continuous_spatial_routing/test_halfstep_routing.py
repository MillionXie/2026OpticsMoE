import pytest
import torch

from .halfstep_routing import ACTIVE_SIZE, CANVAS_SIZE, EXPERT_SIZE, HalfStepRoutingLG


def test_equal_parameter_storage_and_reachable_positions():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        fixed = HalfStepRoutingLG("fixed")
        torch.manual_seed(37)
        sliding = HalfStepRoutingLG("half_step")
    assert (ACTIVE_SIZE, CANVAS_SIZE, EXPERT_SIZE) == (560, 600, 224)
    assert list(fixed.state_dict()) == list(sliding.state_dict()) == [
        "first_phase", "global_phase", "router_phase", "shared_head.weight",
    ]
    assert sum(p.numel() for p in sliding.parameters()) == 683648
    assert all(torch.equal(parameter, sliding.state_dict()[name])
               for name, parameter in fixed.state_dict().items())
    assert fixed.legal_pairs.unique().tolist() == [0, 3, 12, 15]
    assert sliding.legal_pairs.unique().tolist() == list(range(16))
    assert (sliding.coordinates[sliding.legal_pairs].diff(dim=1).abs().amax(-1) >= 224).all()


def test_detector_integrals_and_global_legal_pair():
    model = HalfStepRoutingLG("half_step")
    intensity = torch.rand(2, 600, 600, dtype=torch.float64)
    expected = torch.stack([
        intensity[:, y+102:y+162, x+102:x+162].sum((-2, -1))
        for y, x in model.coordinates.tolist()
    ], dim=1)
    torch.testing.assert_close(model.window_energies(intensity), expected)

    scores = torch.ones(1, 16)
    scores[0, [4, 5, 6]] = torch.tensor([9., 20., 8.])
    scores.requires_grad_()
    indices, power, capture = model.select_pair(scores)
    assert indices.tolist() == [[4, 6]]
    torch.testing.assert_close(power, torch.tensor([[9 / 17, 8 / 17]]))
    torch.testing.assert_close(capture, torch.tensor([17.]))
    power[0, 0].backward()
    assert scores.grad.nonzero()[:, 1].tolist() == [4, 6]


def test_replay_moves_copies_and_rejects_bad_geometry():
    fixed = HalfStepRoutingLG("fixed")
    amplitude = torch.zeros(1, 224, 224)
    amplitude[0, -1, -1] = 1.
    indices = torch.tensor([[4, 6]])
    power = torch.tensor([[.25, .75]])
    entrance = fixed.multiplex(amplitude, indices, power)
    assert entrance.nonzero().tolist() == [[0, 335, 223], [0, 335, 447]]
    torch.testing.assert_close(entrance.square().sum(), torch.tensor(1.))
    with torch.no_grad():
        replay = fixed.forward_with_route(amplitude, fixed.coordinates[indices].float(), power, torch.ones(1))
    assert replay["indices"].tolist() == [[4, 6]]
    with pytest.raises(ValueError, match="overlap"):
        fixed.forward_with_route(amplitude, torch.tensor([[[0, 0], [112, 112]]]), power, torch.ones(1))
    with pytest.raises(ValueError, match="lattice"):
        fixed.forward_with_route(amplitude, torch.tensor([[[0, .5], [336, 336]]]), power, torch.ones(1))


@pytest.mark.parametrize("mode", ["fixed", "half_step"])
def test_natural_replay_and_live_optical_gradients(mode):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = HalfStepRoutingLG(mode)
        amplitude = torch.rand(2, 224, 224)
        result = model(amplitude)
    with torch.no_grad():
        replay = model.forward_with_route(amplitude, result["positions"], result["power"], result["router_capture"])
    for key in ("logits", "ccd_features", "indices", "positions", "power"):
        torch.testing.assert_close(result[key], replay[key], rtol=0., atol=0.)
    result["logits"].sum().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
