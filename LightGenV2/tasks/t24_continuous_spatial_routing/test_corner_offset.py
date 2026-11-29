import pytest
import torch
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing.corner_offset import CornerOffsetLG
from LightGenV2.tasks.t24_continuous_spatial_routing.model import SpatialRoutingLG


def test_fixed_checkpoint_and_zero_calibration_reproduce_original_optics():
    torch.manual_seed(37)
    reference = SpatialRoutingLG("fixed")
    fixed = CornerOffsetLG("fixed")
    offset = CornerOffsetLG("offset")
    with torch.no_grad():
        for phase in (reference.router_phase, reference.first_phase, reference.global_phase):
            phase.normal_(0, .2)
        offset.offset_bias.fill_(.5)
        offset.offset_slope.fill_(.3)
    fixed.load_fixed_state_dict(reference.state_dict())
    offset.load_fixed_state_dict(reference.state_dict())
    assert fixed.state_dict().keys() == reference.state_dict().keys()
    assert set(offset.state_dict()) - set(fixed.state_dict()) == {"offset_bias", "offset_slope"}
    assert offset.offset_bias.numel() + offset.offset_slope.numel() == 16
    amplitude = torch.rand(2, 224, 224)
    expected = reference(amplitude)
    actual = offset(amplitude)
    for out in (fixed(amplitude), actual, offset(amplitude, force_zero=True)):
        for name, target in expected.items():
            assert torch.equal(target, out[name]), name
        assert torch.equal(out["corners"], out["positions"])
        assert torch.equal(out["corners"], reference.corners[out["slots"]])
        assert not torch.count_nonzero(out["offsets"])
    for out in (expected, actual):
        F.cross_entropy(out["logits"], torch.tensor([0, 1])).backward()
    for name, old in reference.named_parameters():
        assert torch.equal(old.grad, dict(offset.named_parameters())[name].grad), name
    for calibration in (offset.offset_bias, offset.offset_slope):
        assert torch.isfinite(calibration.grad).all() and calibration.grad.norm() > 0


def test_inward_moments_use_selected_windows_with_their_original_gate_powers():
    model = CornerOffsetLG()
    ccd = torch.zeros(2, 518, 518)
    # All four corners enter Top-2 across the two specimens. Increasing image y/x
    # point inward at E1, whereas they point outward at E4.
    for batch, slot, dy, dx, value in [(0, 0, -30, 29, 3), (0, 3, 29, -30, 2),
                                        (1, 1, 29, 29, 4), (1, 2, -30, -30, 1)]:
        y, x = model.router_centers[slot]
        ccd[batch, y + dy, x + dx] = value
    # Energy outside the fixed measurement windows cannot steer these copies.
    ccd[:, 259, 259] = 100
    with torch.no_grad():
        model.offset_bias.fill_(.5)
        model.offset_slope.fill_(.25)
    positions, power, capture = model.route_from_ccd(ccd)
    corners, base_power, base_capture = model.route_from_ccd(ccd, force_zero=True)
    assert torch.equal(corners, model.corners[torch.tensor([[0, 3], [1, 2]])])
    assert torch.equal(positions - corners, torch.tensor([[[8, 24], [-8, -24]], [[24, -8], [-24, 8]]]))
    assert torch.equal(power, base_power) and torch.equal(capture, base_capture)
    torch.testing.assert_close(power, torch.tensor([[.6, .4], [.8, .2]]))


def test_intervention_uses_same_weights_and_restores_routing_afterwards():
    torch.manual_seed(53)
    offset = CornerOffsetLG()
    fixed = CornerOffsetLG("fixed")
    state = fixed.state_dict()
    offset.load_fixed_state_dict(state)
    with torch.no_grad():
        offset.offset_bias[:, 0] = 2.0
        offset.offset_bias[:, 1] = .3
        offset.offset_slope[:, 1] = .2
        amplitude = torch.rand(2, 224, 224)
        on = offset(amplitude)
        off = offset(amplitude, force_zero=True)
        again = offset(amplitude)
        base = fixed(amplitude)
    for name in ("corners", "power", "router_capture", "slots"):
        assert torch.equal(on[name], off[name])
    for name in off:
        assert torch.equal(off[name], base[name])
        assert torch.equal(on[name], again[name])
    assert torch.equal(on["offsets"][..., 0].abs(), torch.full((2, 2), 32.0))
    assert ((on["positions"] >= 0) & (on["positions"] <= 254)).all()
    assert not torch.equal(on["logits"], off["logits"])
    assert torch.count_nonzero(off["offsets"]) == 0
    assert all(torch.equal(offset.state_dict()[k], v) for k, v in state.items())


def test_dark_ccd_has_finite_gate_and_moments():
    model = CornerOffsetLG()
    ccd = torch.zeros(1, 518, 518)
    xy, power, capture = model.route_from_ccd(ccd)
    assert torch.isfinite(xy).all() and torch.equal(power, torch.full((1, 2), .5))
    assert capture.item() == 0
    with pytest.raises(ValueError, match="four-tensor"):
        model.load_fixed_state_dict(model.state_dict())
