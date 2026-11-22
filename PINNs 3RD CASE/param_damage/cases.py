"""Test cases: the six Step 2 cases (unchanged) plus one non-Gaussian damage.

The Step 2 damages are Gaussian, the same family as the parametric model, so the
model can match them exactly. The extra case `step30` is a smoothed step (a flat
30 % plateau with tanh edges), which the Gaussian model cannot represent. It shows
how the method behaves when the damage shape is wrong.

    d(x) = s * 0.5 * [tanh((x - c + h) / e) - tanh((x - c - h) / e)]

with c = 0.5, half width h = 0.05 (plateau width 0.10 L), edge e = 0.01. The true
half-maximum points are at c +/- h, so the true FWHM is 2h = 0.10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beam_damage.cases import CASES, Case


@dataclass(frozen=True)
class StepSpot:
    center: float
    severity: float
    half_width: float
    edge: float

    @property
    def fwhm(self) -> float:
        return 2.0 * self.half_width

    @property
    def sigma(self) -> float:
        # Only used by Step 2's metrics to mask out the damage zone (|x - c| > 3 sigma)
        # when measuring background artefacts. Chosen so the mask starts 3 edge widths
        # outside the plateau.
        return (self.half_width + 3.0 * self.edge) / 3.0


class StepCase(Case):
    def d(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=float)
        for s in self.spots:
            out += s.severity * 0.5 * (np.tanh((x - s.center + s.half_width) / s.edge)
                                       - np.tanh((x - s.center - s.half_width) / s.edge))
        return out


STEP30 = StepCase("step30", "Smoothed step (non-Gaussian), 30 %, x = 0.45-0.55",
                  [StepSpot(0.5, 0.30, 0.05, 0.01)])

ALL_CASES: list[Case] = [*CASES, STEP30]
ALL_BY_NAME = {c.name: c for c in ALL_CASES}
