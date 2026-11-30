import pytest
import torch
from torch.nn import functional as F

from .corner_offset import CornerOffsetLG
from .position_registered_mask import PositionRegisteredMaskLG


def test_native_absolute_and_local_zero_offset_reproduce_shared_model():
    torch.manual_seed(37)
    reference = CornerOffsetLG("recoverable_offset").eval()
    control = PositionRegisteredMaskLG(registration="absolute").eval()
    registered = PositionRegisteredMaskLG().eval()
    for model in (control, registered):
        model.load_state_dict(reference.state_dict(), strict=True)
        assert model.state_dict().keys() == reference.state_dict().keys()
    amplitude = torch.rand(2, 224, 224)
    with torch.no_grad():
        expected = reference(amplitude)
        absolute = control(amplitude)
        local = registered(amplitude)
    for key in expected:
        assert torch.equal(absolute[key], expected[key]), key
    for key in ("positions", "power", "router_capture", "slots", "corners", "offsets"):
        assert torch.equal(local[key], expected[key]), key
    for key in ("ccd_features", "logits"):
        torch.testing.assert_close(local[key], expected[key], rtol=1e-5, atol=2e-6)
    assert torch.count_nonzero(expected["offsets"]) == 0


@pytest.mark.parametrize("positions", [
    [[[3., 8.], [249., 243.]]],
    [[[3.25, 8.5], [249.75, 243.125]]],
])
def test_local_mask_matches_amplitudes_at_original_shifted_positions(positions):
    torch.manual_seed(53)
    registered = PositionRegisteredMaskLG()
    absolute = PositionRegisteredMaskLG(registration="absolute")
    absolute.load_state_dict(registered.state_dict(), strict=True)
    amplitude = torch.rand(1, 224, 224)
    positions = torch.tensor(positions)
    power = torch.tensor([[.3, .7]])
    local = registered.first_mask_field(amplitude, positions, power)
    control = absolute.first_mask_field(amplitude, positions, power)
    torch.testing.assert_close(local.abs(), control.abs(), rtol=1e-5, atol=2e-7)
    torch.testing.assert_close(local.flatten(1).norm(dim=1), torch.ones(1))
    assert not torch.equal(local, control)
    if bool((positions == positions.round()).all()):
        corners = registered.corners[torch.tensor([[0, 3]])].to(torch.float32)
        native = registered.first_mask_field(amplitude, corners, power)
        for integer_corner, location in zip(corners[0].long().tolist(), positions[0].long().tolist()):
            y, x = integer_corner
            moved_y, moved_x = location
            torch.testing.assert_close(local[:, moved_y:moved_y+224, moved_x:moved_x+224],
                                       native[:, y:y+224, x:x+224], rtol=1e-5, atol=2e-7)


def test_frozen_route_entry_has_finite_optical_gradients_and_exact_receipt():
    torch.manual_seed(17)
    model = PositionRegisteredMaskLG().eval()
    amplitude = torch.rand(2, 224, 224)
    positions = torch.tensor([[[1.5, 6.2], [246.8, 253.]], [[0.1, 252.2], [252.5, 6.9]]])
    power = torch.tensor([[.2, .8], [.7, .3]])
    capture = torch.tensor([.27, .31])
    output = model.forward_with_route(amplitude, positions, power, capture)
    assert torch.equal(output["slots"], torch.tensor([[0, 3], [1, 2]]))
    assert torch.equal(output["positions"], positions)
    assert torch.equal(output["power"], power)
    assert torch.equal(output["router_capture"], capture)
    F.cross_entropy(output["logits"], torch.tensor([2, 7])).backward()
    for parameter in (model.first_phase, model.global_phase, model.shared_head.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0
    for parameter in (model.offset_bias, model.offset_slope, model.router_phase):
        assert parameter.grad is None
    assert torch.count_nonzero(model.first_phase.grad[224:254]) == 0
    assert torch.count_nonzero(model.first_phase.grad[:, 224:254]) == 0
