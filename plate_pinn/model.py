"""Plate PINN: one tanh MLP per output field (Haghighat et al. 2021 use separate networks).

    mixed:        (x, y) -> u, v, s_xx, s_yy, s_xy
    displacement: (x, y) -> u, v

Inputs are mapped from the domain's bounding box to [-1, 1]^2 (as beam_pinn does for x).
Outputs are multiplied by the problem's field scales, so each network only has to
produce O(1) values even when, e.g., s_xy is 30x smaller than s_xx (carbon/epoxy).
"""

from __future__ import annotations

import torch
from torch import nn

from beam_pinn.model import MLP

from .physics import STRESS


def output_names(form: str) -> tuple[str, ...]:
    return ("u", "v") + (STRESS if form == "mixed" else ())


class PlatePINN(nn.Module):
    def __init__(self, form: str, bbox: tuple[float, float, float, float], scales: dict[str, float],
                 width: int = 40, depth: int = 4):
        super().__init__()
        self.form = form
        self.names = output_names(form)
        self.nets = nn.ModuleDict({k: MLP(width, depth, in_dim=2, out_dim=1) for k in self.names})
        x0, x1, y0, y1 = bbox
        self.register_buffer("lo", torch.tensor([x0, y0]))
        self.register_buffer("hi", torch.tensor([x1, y1]))
        self.register_buffer("out_scale", torch.tensor([float(scales[k]) for k in self.names]))

    def forward(self, xy: torch.Tensor) -> dict[str, torch.Tensor]:
        z = 2.0 * (xy - self.lo) / (self.hi - self.lo) - 1.0
        return {k: self.out_scale[i] * self.nets[k](z) for i, k in enumerate(self.names)}
