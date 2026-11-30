"""Compare the fixed pupil with corner masks in the coordinates of each routed copy."""

import torch
from torch.nn import functional as F

from .corner_offset import CornerOffsetLG


def translate_patches(patches, dy, dx, *, pad_mode="constant"):
    """Bilinear destination-grid sampling with a 225² output footprint."""
    wy = dy[..., None, None]
    wx = dx[..., None, None]
    rows = ((1 - wy) * F.pad(patches, (0, 0, 0, 1), mode=pad_mode)
            + wy * F.pad(patches, (0, 0, 1, 0), mode=pad_mode))
    return ((1 - wx) * F.pad(rows, (0, 1, 0, 0), mode=pad_mode)
            + wx * F.pad(rows, (1, 0, 0, 0), mode=pad_mode))


class PositionRegisteredMaskLG(CornerOffsetLG):
    """Use the original phase tensors with either absolute or registered first masks.

    With local registration each selected corner supplies its original 224² phase
    template. Amplitude and phase-angle maps are sampled independently at the
    destination pixels. Unit-modulus phase modulation precedes the coherent sum
    and common propagation. This models addressable phase modulation in simulation.
    """

    def __init__(self, mode="recoverable_offset", num_classes=8, *, registration="local"):
        super().__init__(mode, num_classes)
        if registration not in {"absolute", "local"}:
            raise ValueError("Use 'absolute' or 'local' first-mask registration")
        self.registration = registration

    def first_mask_field(self, amplitude, positions, power):
        """Return the complex 478² field just after first modulation and placement."""
        if self.registration == "absolute":
            return self.multiplex(amplitude, positions, power) * self.transmission(self.first_phase)

        # The four allowed neighborhoods are disjoint in position space. Recover
        # the original slot without measuring or recomputing the optical gates.
        bottom, right = (positions > 127).long().unbind(-1)
        slots = 2 * bottom + right
        anchors = (0, 254)
        templates = torch.stack([self.first_phase[y:y+224, x:x+224] for y in anchors for x in anchors])
        base = positions.floor().long().clamp(0, 253)
        dy, dx = (positions - base).unbind(-1)

        # Translate the real amplitude exactly as in SpatialRoutingLG.multiplex.
        # Sample physical angles separately, extending the edge phase where the
        # input interpolation produces a fractional one-pixel fringe.
        radii = translate_patches(amplitude[:, None], dy, dx) * power.sqrt()[..., None, None]
        angles = translate_patches(2 * torch.pi * torch.sigmoid(templates[slots]), dy, dx, pad_mode="replicate")
        patches = radii * torch.exp(1j * angles)
        starts = base[..., 0] * 478 + base[..., 1]
        indices = starts[..., None, None] + self.patch_index
        field = patches.new_zeros(len(amplitude), 478 * 478)
        field = field.scatter_add(1, indices.flatten(1), patches.flatten(1))
        field = field / field.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return field.reshape(-1, 478, 478)

    @staticmethod
    def _normalize_amplitude(amplitude):
        if amplitude.ndim != 3 or amplitude.shape[-2:] != (224, 224):
            raise ValueError("Expected encoded Bx224x224 amplitudes")
        return amplitude / amplitude.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)

    def _classify_route(self, amplitude, positions, power, capture):
        first = F.pad(self.first_mask_field(amplitude, positions, power), (20,) * 4)
        field = self.oeo(self.propagator(first))
        global_mask = F.pad(self.transmission(self.global_phase), (20,) * 4, value=1)
        field = self.oeo(self.propagator(field * global_mask))
        active = field[:, 20:498, 20:498].abs().square()
        features = F.adaptive_avg_pool2d(active[:, None], 28).flatten(1)
        features = features / features.mean(1, keepdim=True).clamp_min(1e-20)
        bottom, right = (positions > 127).long().unbind(-1)
        slots = 2 * bottom + right
        corners = self.corners[slots].to(positions.dtype)
        return dict(logits=self.shared_head(features), ccd_features=features,
                    positions=positions, power=power, router_capture=capture,
                    slots=slots, corners=corners, offsets=positions-corners)

    def forward_with_route(self, amplitude, positions, power, capture):
        """Classify with the exact same frozen route in all comparison arms."""
        batch = len(amplitude)
        if positions.shape != (batch, 2, 2) or power.shape != (batch, 2) or capture.shape != (batch,):
            raise ValueError("Expected frozen positions, power and capture for two beams per image")
        amplitude = self._normalize_amplitude(amplitude)
        return self._classify_route(amplitude, positions, power, capture)

    def forward(self, amplitude, *, force_zero=False):
        amplitude = self._normalize_amplitude(amplitude)
        field = amplitude * self.transmission(self.router_phase)
        intensity = self.propagator(F.pad(field, (147,) * 4)).abs().square()
        positions, power, capture = self.route_from_ccd(intensity, force_zero=force_zero)
        return self._classify_route(amplitude, positions, power, capture)
