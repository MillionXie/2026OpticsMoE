"""Matched free-space and 4f optical experts on the original Top-2 face."""

import torch
from torch.nn import functional as F

from LightGenV2.tasks.t24_continuous_spatial_routing.position_registered_mask import translate_patches

from .model import HeterogeneousFiberLG, SLOT_SIDE, SLOTS_YX


LOW_CUTOFF = .075  # cycles per encoded-plane pixel
BAND_UPPER_CUTOFF = .225
ROLLOFF = .015


def passbands(side=SLOT_SIDE, dtype=torch.float32):
    """Passive radial amplitude transmissions on the unshifted periodic DFT grid."""
    axis = torch.fft.fftfreq(side, dtype=dtype)
    radius = (axis[:, None].square() + axis.square()).sqrt()
    low = torch.sigmoid((LOW_CUTOFF - radius) / ROLLOFF)
    band = torch.sigmoid((radius - LOW_CUTOFF) / ROLLOFF)
    band = band * torch.sigmoid((BAND_UPPER_CUTOFF - radius) / ROLLOFF)
    shared = ((low.square() + band.square()) * .5).sqrt()
    return low, band, shared


class FourierExpertsLG(HeterogeneousFiberLG):
    """Use the same phase parameters in the spatial or Fourier plane of each expert.

    Each 4f relay is a periodic 224x224 DFT simulation with unitary transforms.
    Its passive amplitude pupil never normalizes the transmitted field. The two
    selected fields are coherently combined before the common free-space path.
    """

    def __init__(self, arm, num_classes=8, *, fourier_slots=(0, 1)):
        super().__init__('diffraction', num_classes)
        valid_arms = {'diffraction', 'fourier_shared', 'fourier_diverse', 'fourier_diverse_swap'}
        if arm not in valid_arms:
            raise ValueError(f'Unknown 4f arm: {arm}')
        slots = () if arm == 'diffraction' else tuple(fourier_slots)
        if slots and (len(slots) != 2 or len(set(slots)) != 2
                      or any(type(slot) is not int or not 0 <= slot < 4 for slot in slots)):
            raise ValueError('The 4f branch requires two distinct, ordered physical slots')
        if arm != 'diffraction' and not slots:
            raise ValueError('The 4f branch requires two distinct, ordered physical slots')
        self.arm = arm
        self.fourier_slots = slots
        low, band, shared = passbands()
        types = ['diffraction'] * 4
        apertures = torch.ones(4, SLOT_SIDE, SLOT_SIDE)
        if slots:
            names, pupils = (('fourier_shared',) * 2, (shared,) * 2) if arm == 'fourier_shared' else (
                ('fourier_low', 'fourier_band'), (low, band))
            for slot, expert, pupil in zip(slots, names, pupils):
                types[slot] = expert
                apertures[slot] = pupil
        self.expert_types = tuple(types)
        self.register_buffer('expert_pupils', apertures, persistent=False)
        self.register_buffer('is_fourier', torch.tensor([i in slots for i in range(4)]), persistent=False)
        pixels = torch.arange(478**2).reshape(478, 478)
        patches = [pixels[y:y + SLOT_SIDE, x:x + SLOT_SIDE] for y, x in SLOTS_YX]
        self.register_buffer('expert_pixels', torch.stack(patches), persistent=False)

    @staticmethod
    def normalized_input(amplitude):
        if amplitude.ndim != 3 or amplitude.shape[-2:] != (SLOT_SIDE, SLOT_SIDE):
            raise ValueError('Expected encoded Bx224x224 amplitudes')
        return amplitude / amplitude.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)

    def routed_patches(self, amplitude, slots, power, *, normalization=None):
        """Compute local expert outputs using the common pre-expert normalization."""
        gain = power.sqrt()
        if normalization is None:
            total_power = power.sum(1) * amplitude.square().sum((-2, -1))
            normalization = total_power.sqrt().clamp_min(1e-12)
        gain = gain / normalization[:, None]
        incident = amplitude[:, None] * gain[..., None, None]
        mask = self.transmission(self.first_phase.flatten()[self.expert_pixels[slots]])
        spatial = incident * mask
        if not self.fourier_slots:
            return incident, spatial
        # Both exposures are copies of the same image up to a real scalar.
        spectrum = torch.fft.fft2(amplitude, norm='ortho')[:, None] * gain[..., None, None]
        filtered = torch.fft.ifft2(spectrum * self.expert_pupils[slots] * mask, norm='ortho')
        output = torch.where(self.is_fourier[slots][..., None, None], filtered, spatial)
        return incident, output

    def placement(self, patches, positions, slots, at_corners):
        if at_corners:
            indices = self.expert_pixels[slots]
        else:
            base = positions.floor().long().clamp(0, 253)
            dy, dx = (positions - base).unbind(-1)
            patches = translate_patches(patches, dy, dx)
            starts = base[..., 0] * 478 + base[..., 1]
            indices = starts[..., None, None] + self.patch_index
        return patches, indices

    @staticmethod
    def coherent_sum(patches, indices):
        canvas = patches.new_zeros(len(patches), 478 * 478)
        canvas = canvas.scatter_add(1, indices.flatten(1), patches.flatten(1))
        return canvas.reshape(-1, 478, 478)

    def place_patches(self, patches, positions, slots, at_corners):
        """Place and coherently sum complex outputs with the original bilinear rule."""
        translated, indices = self.placement(patches, positions, slots, at_corners)
        return self.coherent_sum(translated, indices), translated

    def translated_incident(self, amplitude, positions, slots, power):
        # The norm is formed on the same placed, real field as the fixed-mask
        # baseline, including fractional interpolation and any overlap.
        unnormalized = amplitude[:, None] * power.sqrt()[..., None, None]
        canvas, translated = self.place_patches(unnormalized, positions, slots, False)
        scale = canvas.flatten(1).norm(dim=1).clamp_min(1e-12)
        return translated / scale[:, None, None, None], scale

    @staticmethod
    def per_slot(slots, values):
        return values.new_zeros(len(values), 4).scatter(1, slots, values)

    def classify_route(self, amplitude, positions, slots, power, capture, *, at_corners, diagnostics):
        if not self.fourier_slots:
            # Reuse the baseline's absolute spatial phase and operation order.
            entrance = self.multiplex(amplitude, positions, power)
            transmitted = entrance * self.transmission(self.first_phase)
            if diagnostics:
                if at_corners:
                    incident_power = self.slot_power(transmitted)
                else:
                    incident, _ = self.translated_incident(amplitude, positions, slots, power)
                    incident_power = self.per_slot(slots, incident.square().sum((-2, -1)))
                exit_power = placed_power = incident_power
        elif at_corners:
            incident, output = self.routed_patches(amplitude, slots, power)
            transmitted, placed = self.place_patches(output, positions, slots, True)
            if diagnostics:
                incident_power = self.per_slot(slots, incident.square().sum((-2, -1)))
                exit_power = self.per_slot(slots, output.abs().square().sum((-2, -1)))
                placed_power = self.per_slot(slots, placed.abs().square().sum((-2, -1)))
        else:
            incident, scale = self.translated_incident(amplitude, positions, slots, power)
            _, local = self.routed_patches(amplitude, slots, power, normalization=scale)
            translated, indices = self.placement(local, positions, slots, False)
            phase_at_destination = self.transmission(self.first_phase.flatten()[indices])
            is_fourier = self.is_fourier[slots]
            placed = torch.where(is_fourier[..., None, None], translated, incident * phase_at_destination)
            transmitted = self.coherent_sum(placed, indices)
            if diagnostics:
                pre = incident.square().sum((-2, -1))
                post = torch.where(is_fourier, local.abs().square().sum((-2, -1)), pre)
                incident_power = self.per_slot(slots, pre)
                exit_power = self.per_slot(slots, post)
                placed_power = self.per_slot(slots, placed.abs().square().sum((-2, -1)))

        field = self.oeo(self.propagator(F.pad(transmitted, (20,) * 4)))
        global_mask = F.pad(self.transmission(self.global_phase), (20,) * 4, value=1)
        field = self.oeo(self.propagator(field * global_mask))
        intensity = field[:, 20:498, 20:498].abs().square()
        features = F.adaptive_avg_pool2d(intensity[:, None], 28).flatten(1)
        features = features / features.mean(1, keepdim=True).clamp_min(1e-20)
        result = dict(logits=self.shared_head(features), ccd_features=features,
                      positions=positions, power=power, router_capture=capture)
        if diagnostics:
            # Per-branch placed powers add to total coherent power for disjoint patches.
            # For overlapping patches coherent_power also records their interference.
            result.update(selected_slots=slots, slot_gate_power=self.per_slot(slots, power),
                          pre_expert_power=incident_power, pre_fiber_power=incident_power,
                          post_filter_power=exit_power, transmitted_power=placed_power,
                          coherent_power=transmitted.abs().square().sum((-2, -1)))
        return result

    def forward_with_route(self, amplitude, positions, power, capture, *, slots=None, diagnostics=False):
        """Replay two explicit coordinates and powers without retrieving new routing data."""
        amplitude = self.normalized_input(amplitude)
        batch = len(amplitude)
        if positions.shape != (batch, 2, 2) or power.shape != (batch, 2) or capture.shape != (batch,):
            raise ValueError('Expected two positions, two gate powers and one capture per image')
        if slots is None:
            bottom, right = (positions > 127).long().unbind(-1)
            slots = 2 * bottom + right
        elif slots.shape != (batch, 2) or slots.dtype != torch.long:
            raise ValueError('Expected integer Bx2 explicit slots')
        at_corners = not positions.requires_grad and torch.equal(positions, self.corners[slots])
        return self.classify_route(amplitude, positions, slots, power, capture,
                                   at_corners=at_corners, diagnostics=diagnostics)

    def forward(self, amplitude, *, diagnostics=False, forced_slots=None, forced_power=None, forced_mask=None):
        """Use optical Top-2, with optional class-blind forced assignments for selected rows."""
        amplitude = self.normalized_input(amplitude)
        positions, power, capture, route = self.diagnostic_route(amplitude)
        slots = route['selected_slots']
        if forced_slots is not None:
            if forced_slots.shape != slots.shape or forced_slots.dtype != torch.long:
                raise ValueError('Expected integer Bx2 forced slots')
            if forced_power is None:
                forced_power = torch.full_like(power, .5)
            if forced_power.shape != power.shape:
                raise ValueError('Expected Bx2 forced powers')
            if forced_mask is None:
                slots, power = forced_slots, forced_power
            else:
                if forced_mask.shape != (len(amplitude),) or forced_mask.dtype != torch.bool:
                    raise ValueError('Expected a boolean forced-row mask')
                slots = torch.where(forced_mask[:, None], forced_slots, slots)
                power = torch.where(forced_mask[:, None], forced_power, power)
            positions = self.corners[slots].to(amplitude.dtype)
            capture = route['router_port_energy'].gather(1, slots).sum(1)
        elif forced_power is not None or forced_mask is not None:
            raise ValueError('Specify the forced slots with forced weights or row mask')
        result = self.classify_route(amplitude, positions, slots, power, capture,
                                     at_corners=True, diagnostics=diagnostics)
        if diagnostics:
            result.update(router_port_energy=route['router_port_energy'], dense_power=route['dense_power'])
        return result
