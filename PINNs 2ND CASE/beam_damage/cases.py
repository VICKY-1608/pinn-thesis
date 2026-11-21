"""Damage test cases with known answers.

Model:  E(x) = E0 * (1 - d(x)),  d(x) = sum_k s_k * exp(-(x - c_k)^2 / (2 sigma_d^2))

Unlike Step 1 (manufactured solution: pick w and E, derive q), here the LOAD is
fixed and identical for every case, exactly as in a real test: a uniform load q0.
Damage therefore changes only the deflection, never the load. If q were derived
from the damaged E, the damage would be visible in q itself and the inverse
problem would be trivial.

Simply supported + uniform load is statically determinate, so the bending moment
is known independently of E:   M(x) = q0 x (x - 1) / 2     (M'' = q0, M(0)=M(1)=0)
The deflection follows from w'' = M / (E I) integrated twice with w(0) = w(1) = 0.
This is done numerically on a 200 001-point grid (error ~1e-11), so the reference
answers are exact to all practical purposes.

q0 = 384/5 makes the healthy mid-span deflection exactly 1 (same O(1)
nondimensional scaling as Step 1, which the networks are tuned for).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

E0 = 1.0
I_SECTION = 1.0
Q0 = 384.0 / 5.0
SIGMA_D = 0.03  # Gaussian damage std -> FWHM = 2.355 * 0.03 = 0.071 L (~3 sensor spacings)
FWHM_FACTOR = 2.0 * np.sqrt(2.0 * np.log(2.0))


@dataclass(frozen=True)
class Spot:
    center: float
    severity: float
    sigma: float = SIGMA_D

    @property
    def fwhm(self) -> float:
        return FWHM_FACTOR * self.sigma


@dataclass
class Case:
    name: str
    description: str
    spots: list[Spot] = field(default_factory=list)

    # ---- true fields (numpy in, numpy out) ----------------------------------
    def d(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=float)
        for s in self.spots:
            out += s.severity * np.exp(-((x - s.center) ** 2) / (2 * s.sigma**2))
        return out

    def E(self, x: np.ndarray) -> np.ndarray:
        return E0 * (1.0 - self.d(x))

    @staticmethod
    def M(x: np.ndarray) -> np.ndarray:
        return Q0 * x * (x - 1.0) / 2.0

    def __post_init__(self):
        self._grid = None

    def _solve(self):
        if self._grid is None:
            xg = np.linspace(0.0, 1.0, 200_001)
            k = self.M(xg) / (self.E(xg) * I_SECTION)  # curvature w''
            h = xg[1] - xg[0]
            slope = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) * h / 2)])  # w'(x) - w'(0)
            w0 = np.concatenate([[0.0], np.cumsum((slope[1:] + slope[:-1]) * h / 2)])
            w = w0 - w0[-1] * xg  # choose w'(0) so that w(1) = 0
            self._grid = (xg, w, k)
        return self._grid

    def w(self, x: np.ndarray) -> np.ndarray:
        xg, wg, _ = self._solve()
        return np.interp(x, xg, wg)

    # ---- torch wrappers for the PINN (data generation / diagnostics only) --
    def torch_fn(self, name: str):
        f = getattr(self, name)
        return lambda x: torch.as_tensor(f(x.detach().cpu().numpy()), dtype=x.dtype)


def q_load(x: torch.Tensor) -> torch.Tensor:
    """Uniform load, differentiable-shape-safe."""
    return torch.full_like(x, Q0)


CASES: list[Case] = [
    Case("healthy", "No damage (false-alarm check)", []),
    Case("mid10", "One damage at mid-span, 10 %", [Spot(0.5, 0.10)]),
    Case("mid30", "One damage at mid-span, 30 %", [Spot(0.5, 0.30)]),
    Case("mid50", "One damage at mid-span, 50 %", [Spot(0.5, 0.50)]),
    Case("support30", "One damage near support (x = 0.1), 30 %", [Spot(0.1, 0.30)]),
    Case("two", "Two damages: x = 0.3 (30 %) and x = 0.7 (20 %)", [Spot(0.3, 0.30), Spot(0.7, 0.20)]),
]
CASES_BY_NAME = {c.name: c for c in CASES}
