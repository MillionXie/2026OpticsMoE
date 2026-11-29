import pytest
import torch
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing.corner_offset import CornerOffsetLG, _RecoverableClamp
from LightGenV2.tasks.t24_continuous_spatial_routing.model import SpatialRoutingLG


@pytest.mark.parametrize("mode", ["offset", "recoverable_offset"])
def test_fixed_checkpoint_and_zero_calibration_reproduce_original_optics(mode):
    torch.manual_seed(37)
    reference = SpatialRoutingLG("fixed")
    fixed = CornerOffsetLG("fixed")
    offset = CornerOffsetLG(mode)
    calibration_names = ("offset_bias", "offset_slope")
    calibrations = [getattr(offset, name) for name in calibration_names]
    with torch.no_grad():
        for phase in (reference.router_phase, reference.first_phase, reference.global_phase):
            phase.normal_(0, .2)
        for p in calibrations:
            p.fill_(.5)
    fixed.load_fixed_state_dict(reference.state_dict())
    offset.load_fixed_state_dict(reference.state_dict())
    assert fixed.state_dict().keys() == reference.state_dict().keys()
    assert set(offset.state_dict()) - set(fixed.state_dict()) == set(calibration_names)
    assert sum(p.numel() for p in calibrations) == 16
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
    for calibration in calibrations:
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


def test_directional_surrogate_exact_gradients_at_interior_and_both_bounds():
    points = torch.tensor([-.6, 0, .3, 1., 1.6], requires_grad=True)
    for upstream, expected in [
        (1., [0, 0, 1, 1, 1]),
        (-1., [-1, -1, -1, 0, 0]),
        (0., [0, 0, 0, 0, 0]),
    ]:
        actual = _RecoverableClamp.apply(points)
        assert torch.equal(actual, points.clamp(0,1))
        grad, = torch.autograd.grad(actual.sum() * upstream, points)
        assert torch.equal(grad, torch.tensor(expected, dtype=torch.float32))


def test_recoverable_mode_retains_exact_clipped_predictions_at_arbitrary_weights():
    legacy, recoverable = CornerOffsetLG(), CornerOffsetLG("recoverable_offset")
    with torch.no_grad():
        # Produce negative, interior and saturated values, including image dependence.
        legacy.offset_bias.copy_(torch.tensor([[-.4, .6], [1.2, .4], [.32, -.1], [1.4, .3]]))
        legacy.offset_slope.copy_(torch.tensor([[.3, -.12], [1.1, -.91], [.87, -.4], [.2, .5]]))
    recoverable.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy.state_dict().keys() == recoverable.state_dict().keys()
    for model_eval in (False, True):
        legacy.train(not model_eval)
        recoverable.train(not model_eval)
        amp = torch.rand(2, 224, 224)
        for force_zero in (False, True):
            old = legacy(amp, force_zero=force_zero)
            new = recoverable(amp, force_zero=force_zero)
            for k in old:
                assert torch.equal(old[k], new[k]), k


@pytest.mark.parametrize("start,objective", [(-.05, -1.), (1.05, 1.)])
def test_adam_can_reenter_from_strictly_clipped_fraction(start,objective):
    ccd = torch.ones(1, 518, 518)
    results = {}
    for mode in ("offset", "recoverable_offset"):
        model = CornerOffsetLG(mode)
        with torch.no_grad():
            model.offset_bias.fill_(start)
        optimizer = torch.optim.Adam([model.offset_bias, model.offset_slope], lr=.02)
        for _ in range(9):
            optimizer.zero_grad(set_to_none=True)
            with model.capture_offset_trace() as trace:
                positions, _, _ = model.route_from_ccd(ccd)
            corners = model.corners[trace["selected_slots"]]
            inward = torch.where(corners == 0, 1., -1.)
            loss = (positions*inward*objective).sum()
            loss.backward()
            optimizer.step()
        results[mode] = trace["fraction"]
    assert torch.equal(results["offset"], torch.full_like(results["offset"], float(start>1)))
    assert ((results["recoverable_offset"] > 0) & (results["recoverable_offset"] < 1)).all()


def test_legacy_clipped_negative_inputs_have_zero_gradient_and_observation_is_passive():
    model = CornerOffsetLG()
    with torch.no_grad():
        model.offset_bias.fill_(-.05)
        model.offset_slope.fill_(.01)
    ccd = torch.rand(2,518,518,requires_grad=True)
    args = (ccd, model.offset_bias, model.offset_slope)
    plain = model.route_from_ccd(ccd)
    old_grad = torch.autograd.grad(plain[0].sum()+plain[1].square().sum(), args)
    with model.capture_offset_trace() as record:
        traced = model.route_from_ccd(ccd)
    new_grad = torch.autograd.grad(traced[0].sum()+traced[1].square().sum(), args)
    assert all(torch.equal(v,w) for v,w in zip(plain,traced))
    assert all(torch.equal(v,w) for v,w in zip(old_grad,new_grad))
    assert all(torch.count_nonzero(g) == 0 for g in new_grad[1:])
    assert record["raw_fraction"].max() < 0 and record["fraction"].count_nonzero() == 0
    assert not any(v.requires_grad for v in record.values())
    assert (model.offset_bias < 0).all()
