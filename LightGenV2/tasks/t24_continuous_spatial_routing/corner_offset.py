"""Input-dependent inward displacement of the original two selected corner copies."""
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from .model import SpatialRoutingLG


# The inherited optical forward calls locate(amplitude) once. Scope the intervention
# to this forward call so concurrent calls cannot alter one another's routing.
_force_corner = ContextVar("t24_force_corner", default=False)
_fixed_keys = {"first_phase", "global_phase", "router_phase", "shared_head.weight"}


class CornerOffsetLG(SpatialRoutingLG):
    """Original four-port gate, with up to 32 px of inward motion on each axis."""

    max_offset_px = 32.0

    def __init__(self, mode="offset", num_classes=8):
        if mode not in {"offset", "fixed"}:
            raise ValueError(f"Unknown corner-offset mode: {mode}")
        super().__init__(mode="fixed", num_classes=num_classes)
        self.mode = mode
        if mode == "offset":
            self.offset_bias = nn.Parameter(torch.zeros(4, 2))
            self.offset_slope = nn.Parameter(torch.zeros(4, 2))
            self.register_buffer("moment_axis", torch.linspace(-1.0, 1.0, 60), persistent=False)

    def load_fixed_state_dict(self, state):
        """Strictly import all shared tensors and reset the displacement to zero."""
        if set(state) != _fixed_keys:
            raise ValueError("Expected the original four-tensor fixed-router state")
        combined = dict(state)
        if self.mode == "offset":
            combined.update(offset_bias=torch.zeros_like(self.offset_bias),
                            offset_slope=torch.zeros_like(self.offset_slope))
        return self.load_state_dict(combined, strict=True)

    def route_from_ccd(self, intensity, *, force_zero=False):
        """Read the fixed four CCD windows and their local moments in one exposure."""
        energy = self.detect(intensity, self.router_centers, 60)
        dense = (energy + 1e-12) / (energy.sum(1, keepdim=True) + 4e-12)
        slots = dense.topk(2, dim=1).indices
        selected = energy.gather(1, slots)
        capture = selected.sum(1)
        power = (selected + 1e-12) / (capture[:, None] + 2e-12)
        corners = self.corners[slots].to(intensity.dtype)
        if force_zero or self.mode == "fixed":
            return corners, power, capture

        # A positive moment means that the centroid lies toward the interior of
        # the face. The energy comes from the very same pixels as the fixed gate.
        moments = []
        for y, x in self.router_centers:
            window = intensity[:, y-30:y+30, x-30:x+30]
            my = (window.sum(-1) * self.moment_axis).sum(-1)
            mx = (window.sum(-2) * self.moment_axis).sum(-1)
            moments.append(torch.stack((my, mx), dim=-1))
        safe_energy = torch.where(energy > 0, energy, 1)
        moments = torch.stack(moments, dim=1) / safe_energy.unsqueeze(-1)
        inward_sign = torch.where(corners == 0, 1.0, -1.0)
        batch = torch.arange(len(energy), device=energy.device)[:, None]
        inward_moments = inward_sign * moments[batch, slots]
        # torch.clamp passes the one-sided derivative at zero, unlike a ReLU.
        fraction = (self.offset_bias[slots] + self.offset_slope[slots] * inward_moments).clamp(0, 1)
        positions = corners + inward_sign * (self.max_offset_px * fraction)
        return positions, power, capture

    def locate(self, amplitude):
        if self.mode == "fixed":
            return super().locate(amplitude)
        field = amplitude * self.transmission(self.router_phase)
        intensity = self.propagator(F.pad(field, (147,) * 4)).abs().square()
        return self.route_from_ccd(intensity, force_zero=_force_corner.get())

    def forward(self, amplitude, *, force_zero=False):
        token = _force_corner.set(force_zero)
        try:
            out = super().forward(amplitude)
        finally:
            _force_corner.reset(token)
        # The four 32-px neighbourhoods are disjoint; identify the original
        # corner and its rank in Top-2 without repeating any CCD measurements.
        positions = out["positions"]
        bottom, right = (positions > 127).long().unbind(-1)
        slots = 2 * bottom + right
        corners = self.corners[slots].to(positions.dtype)
        out.update(slots=slots, corners=corners, offsets=positions-corners)
        return out
