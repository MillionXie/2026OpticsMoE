"""Matched four-corner and half-window lattice routing on a 560² phase plane."""
import torch
from torch import nn
from torch.nn import functional as F

from LightGenV2.demo_check.pure_optical.models import AngularSpectrumPropagator, PhaseOnly
from LightGenV2.tasks.t17_router_classification.model_four import CONTRACT


EXPERT_SIZE = 224
STRIDE = EXPERT_SIZE // 2
ACTIVE_SIZE = 2 * EXPERT_SIZE + STRIDE
PADDING = 20
CANVAS_SIZE = ACTIVE_SIZE + 2 * PADDING
GRID_SIDE = 4
DETECTOR_SIZE = CONTRACT["router_detector_size"]
DETECTOR_START = PADDING + EXPERT_SIZE // 2 - DETECTOR_SIZE // 2
DETECTOR_END = DETECTOR_START + (GRID_SIDE - 1) * STRIDE + DETECTOR_SIZE


class HalfStepRoutingLG(nn.Module):
    """Choose two nonoverlapping 224² windows on the same absolute phase mask."""

    def __init__(self, mode, num_classes=8):
        super().__init__()
        if mode not in ("fixed", "half_step"):
            raise ValueError(f"Unknown half-step mode: {mode}")
        self.mode = mode
        self.architecture = "halfstep_routing"
        self.first_phase = nn.Parameter(torch.zeros(ACTIVE_SIZE, ACTIVE_SIZE))
        self.global_phase = nn.Parameter(torch.zeros(ACTIVE_SIZE, ACTIVE_SIZE))
        self.router_phase = nn.Parameter(torch.zeros(EXPERT_SIZE, EXPERT_SIZE))
        self.shared_head = nn.Linear(784, num_classes, bias=False)
        self.propagator = AngularSpectrumPropagator(
            wavelength_m=CONTRACT["wavelength_m"],
            pixel_size_m=CONTRACT["pixel_size_m"],
            grid_size=CANVAS_SIZE,
            distance_m=CONTRACT["propagation_m"],
        )

        axis = torch.arange(GRID_SIDE) * STRIDE
        coordinates = torch.cartesian_prod(axis, axis)
        corners = torch.tensor([0, GRID_SIDE - 1, GRID_SIDE * (GRID_SIDE - 1), GRID_SIDE**2 - 1])
        eligible = corners if self.mode == "fixed" else torch.arange(GRID_SIDE**2)
        pairs = torch.combinations(eligible, r=2)
        separation = (coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]]).abs().amax(1)
        pairs = pairs[separation >= EXPERT_SIZE]

        # Precompute the disjoint integer pixel addresses for each full-sized copy.
        pixels = torch.arange(EXPERT_SIZE)
        local = pixels[:, None] * ACTIVE_SIZE + pixels
        starts = coordinates[:, 0] * ACTIVE_SIZE + coordinates[:, 1]
        self.register_buffer("coordinates", coordinates, persistent=False)
        self.register_buffer("corners", coordinates[corners], persistent=False)
        self.register_buffer("legal_pairs", pairs, persistent=False)
        self.register_buffer("placement_pixels", starts[:, None, None] + local, persistent=False)

    def window_energies(self, intensity):
        """Integrate the 16 physical 60² detector windows in row-major order."""
        active = intensity[:, DETECTOR_START:DETECTOR_END, DETECTOR_START:DETECTOR_END]
        windows = active.unfold(1, DETECTOR_SIZE, STRIDE).unfold(2, DETECTOR_SIZE, STRIDE)
        return windows.sum((-2, -1)).flatten(1)

    def select_pair(self, energies):
        """Maximize the regularized product of two legal detector energies."""
        log_energy = (energies + 1e-12).log()
        scores = log_energy[:, self.legal_pairs].sum(-1)
        indices = self.legal_pairs[scores.argmax(1)]
        selected = energies.gather(1, indices)
        order = selected.argsort(dim=1, descending=True, stable=True)
        indices = indices.gather(1, order)
        selected = selected.gather(1, order)
        capture = selected.sum(1)
        power = (selected + 1e-12) / (capture[:, None] + 2e-12)
        return indices, power, capture

    @staticmethod
    def normalize_input(amplitude):
        if amplitude.ndim != 3 or amplitude.shape[-2:] != (EXPERT_SIZE, EXPERT_SIZE):
            raise ValueError("Expected Bx224x224 encoded amplitudes")
        return amplitude / amplitude.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)

    def locate(self, amplitude):
        """Read the phase-only router using a normalized encoded input."""
        field = amplitude * PhaseOnly.transmission(self.router_phase)
        pad = (CANVAS_SIZE - EXPERT_SIZE) // 2
        intensity = self.propagator(F.pad(field, (pad,) * 4)).abs().square()
        return self.select_pair(self.window_energies(intensity))

    def multiplex(self, amplitude, indices, power):
        """Place two copies and normalize their combined coherent entrance field."""
        patches = amplitude[:, None] * power.sqrt()[..., None, None]
        pixels = self.placement_pixels[indices].flatten(1)
        active = amplitude.new_zeros(len(amplitude), ACTIVE_SIZE**2)
        active = active.scatter_add(1, pixels, patches.flatten(1))
        active = active / active.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return active.reshape(-1, ACTIVE_SIZE, ACTIVE_SIZE)

    @staticmethod
    def oeo(field):
        # The same active-face intensity-softsign OEO as T24 at the larger aperture.
        value = field[:, PADDING:-PADDING, PADDING:-PADDING].abs().square()
        value = value / value.mean((-2, -1), keepdim=True).clamp_min(1e-20)
        value = value / (1. + value)
        value = value / value.square().sum((-2, -1), keepdim=True).clamp_min(1e-20).sqrt()
        return F.pad(value, (PADDING,) * 4).to(torch.complex64)

    def classify_route(self, amplitude, indices, power, capture):
        entrance = self.multiplex(amplitude, indices, power)
        first = F.pad(entrance * PhaseOnly.transmission(self.first_phase), (PADDING,) * 4)
        field = self.oeo(self.propagator(first))
        mask = F.pad(PhaseOnly.transmission(self.global_phase), (PADDING,) * 4, value=1.)
        field = self.oeo(self.propagator(field * mask))
        active = field[:, PADDING:-PADDING, PADDING:-PADDING].abs().square()
        features = F.adaptive_avg_pool2d(active[:, None], 28).flatten(1)
        features = features / features.mean(1, keepdim=True).clamp_min(1e-20)
        return dict(logits=self.shared_head(features), ccd_features=features,
                    positions=self.coordinates[indices].to(amplitude.dtype), indices=indices,
                    power=power, router_capture=capture)

    def forward_with_route(self, amplitude, positions, power, capture):
        """Replay any legal grid pair in caller order with frozen power shares."""
        amplitude = self.normalize_input(amplitude)
        batch = len(amplitude)
        if positions.shape != (batch, 2, 2) or power.shape != (batch, 2) or capture.shape != (batch,):
            raise ValueError("Expected two positions, two gate powers and one capture per image")
        locations = positions.to(torch.long)
        if (not torch.equal(positions, locations)
                or not ((locations >= 0) & (locations <= ACTIVE_SIZE - EXPERT_SIZE)).all()
                or (locations.remainder(STRIDE) != 0).any()):
            raise ValueError("Replay positions must lie on the half-step lattice")
        if ((locations[:, 0] - locations[:, 1]).abs().amax(1) < EXPERT_SIZE).any():
            raise ValueError("Replay positions overlap")
        if (not torch.isfinite(power).all() or (power <= 0).any()
                or not torch.allclose(power.sum(1), torch.ones_like(capture), atol=1e-6, rtol=0.)
                or not torch.isfinite(capture).all() or (capture < 0).any()):
            raise ValueError("Replay requires normalized, positive power and nonnegative capture")
        lattice = locations // STRIDE
        indices = lattice[..., 0] * GRID_SIDE + lattice[..., 1]
        return self.classify_route(amplitude, indices, power, capture)

    def forward(self, amplitude):
        amplitude = self.normalize_input(amplitude)
        indices, power, capture = self.locate(amplitude)
        return self.classify_route(amplitude, indices, power, capture)
