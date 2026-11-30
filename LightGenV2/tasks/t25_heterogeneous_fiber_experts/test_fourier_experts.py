import torch

from LightGenV2.tasks.t24_continuous_spatial_routing.model import SpatialRoutingLG

from .fourier_experts import FourierExpertsLG, passbands


def test_identical_control_preserves_mean_passband_power_per_frequency():
    low, band, shared = passbands()
    assert torch.all((low > 0) & (low <= 1))
    assert torch.all((band > 0) & (band <= 1))
    torch.testing.assert_close(shared.square(), .5 * (low.square() + band.square()))
    assert low[0, 0] > .99 and band[0, 0] < .01
    assert band[34, 0] > .98 and low[34, 0] < .01
    assert band[80, 0] < .001


def test_all_diffraction_natural_forward_and_frozen_route_match_original_bitwise():
    torch.manual_seed(171)
    original = SpatialRoutingLG('fixed')
    model = FourierExpertsLG('diffraction')
    with torch.no_grad():
        original.first_phase.normal_(std=.08)
        original.router_phase.normal_(std=.05)
    model.load_state_dict(original.state_dict(), strict=True)
    image = torch.rand(2, 224, 224)
    with torch.inference_mode():
        baseline = original(image)
        result = model(image, diagnostics=True)
        frozen = model.forward_with_route(image, result['positions'], result['power'], result['router_capture'])
    for key in baseline:
        assert torch.equal(result[key], baseline[key]), key
        assert torch.equal(frozen[key], baseline[key]), key
    assert torch.equal(result['pre_expert_power'], result['transmitted_power'])


def test_forced_rows_hold_natural_routes_and_leave_passive_losses_in_field():
    model = FourierExpertsLG('fourier_diverse')
    image = torch.ones(2, 224, 224)
    forced = torch.tensor([[0, 1], [1, 0]])
    with torch.inference_mode():
        natural = model(image, diagnostics=True)
        result = model(image, diagnostics=True, forced_slots=forced, forced_mask=torch.tensor([True, False]))
    assert torch.equal(result['selected_slots'][0], forced[0])
    assert torch.equal(result['selected_slots'][1], natural['selected_slots'][1])
    assert torch.equal(result['power'][0], torch.tensor([.5, .5]))
    assert torch.equal(result['power'][1], natural['power'][1])
    low, band, _ = passbands()
    expected = .5 * torch.stack((low[0, 0], band[0, 0])).square()
    torch.testing.assert_close(result['transmitted_power'][0, :2], expected, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(result['pre_expert_power'][0], torch.tensor([.5, .5, 0., 0.]))
    torch.testing.assert_close(result['post_filter_power'][0], result['transmitted_power'][0])
    torch.testing.assert_close(result['coherent_power'], result['transmitted_power'].sum(1))
    assert result['coherent_power'][0] < .51


def test_swapping_types_preserves_state_and_integer_shift_preserves_local_expert_field():
    op = FourierExpertsLG('fourier_diverse')
    swap = FourierExpertsLG('fourier_diverse_swap', fourier_slots=(1, 0))
    swap.load_state_dict(op.state_dict(), strict=True)
    assert op.expert_types == ('fourier_low', 'fourier_band', 'diffraction', 'diffraction')
    assert swap.expert_types == ('fourier_band', 'fourier_low', 'diffraction', 'diffraction')
    image = torch.rand(1, 224, 224)
    slots = torch.tensor([[0, 1]])
    weights = torch.tensor([[.38, .62]])
    with torch.inference_mode():
        _, local = op.routed_patches(op.normalized_input(image), slots, weights)
        original = op.corners[slots].float()
        shifted = original + torch.tensor([[[3., 8.], [8., -3.]]])
        fixed_canvas, _ = op.place_patches(local, original, slots, True)
        shifted_canvas, _ = op.place_patches(local, shifted, slots, False)
    assert torch.equal(fixed_canvas[0, :224, :224], shifted_canvas[0, 3:227, 8:232])
    assert torch.equal(fixed_canvas[0, :224, 254:478], shifted_canvas[0, 8:232, 251:475])
    torch.testing.assert_close(fixed_canvas.norm(), shifted_canvas.norm())


def test_both_fourier_experts_and_spatial_experts_have_trainable_phase_gradients():
    torch.manual_seed(914)
    model = FourierExpertsLG('fourier_diverse')
    image = torch.rand(2, 224, 224)
    result = model(image, forced_slots=torch.tensor([[0, 1], [2, 3]]))
    result['logits'].square().mean().backward()
    flat = model.first_phase.grad.flatten()
    fractions = flat[model.expert_pixels].norm(dim=(-2, -1))
    assert torch.isfinite(fractions).all() and (fractions > 0).all()


def test_shifted_spatial_beams_in_mixed_use_the_absolute_mask():
    torch.manual_seed(456)
    original = FourierExpertsLG('diffraction')
    mixed = FourierExpertsLG('fourier_diverse')
    with torch.no_grad():
        original.first_phase.normal_(std=.12)
    mixed.load_state_dict(original.state_dict(), strict=True)
    image = torch.rand(1, 224, 224)
    slots = torch.tensor([[2, 3]])
    positions = original.corners[slots].float() + torch.tensor([[[-3., 4.], [-5., -4.]]])
    power = torch.tensor([[.45, .55]])
    capture = torch.zeros(1)
    with torch.inference_mode():
        a = original.forward_with_route(image, positions, power, capture, diagnostics=True)
        b = mixed.forward_with_route(image, positions, power, capture, diagnostics=True)
    torch.testing.assert_close(a['logits'], b['logits'], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(a['transmitted_power'], b['transmitted_power'])


def test_explicit_positions_receive_gradients_even_at_zero_offset():
    torch.manual_seed(914)
    image = torch.rand(1, 224, 224)
    slots = torch.tensor([[0, 1]])
    power = torch.tensor([[.45, .55]])
    capture = torch.zeros(1)
    for arm in ('diffraction', 'fourier_diverse'):
        model = FourierExpertsLG(arm)
        model.requires_grad_(False)
        positions = model.corners[slots].float().requires_grad_(True)
        loss = model.forward_with_route(image, positions, power, capture)['logits'][0, 0]
        loss.backward()
        assert torch.isfinite(positions.grad).all()
        assert positions.grad.norm() > 0
