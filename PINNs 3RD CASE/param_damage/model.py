"""PINN with a parametric stiffness:

    E(x) = E0 * prod_k (1 - g_k(x)),   g_k(x) = s_k exp(-(x - c_k)^2 / 2 sigma_k^2)
    d(x) = 1 - E / E0

For damages that do not overlap this is exactly E0 (1 - sum_k g_k), the form used to
make the test cases (their tails at 0.4 L apart are ~1e-39). The product keeps E > 0
when two fitted damages sit on top of each other (s_1 + s_2 could exceed 1 in the sum).

The deflection is still the Step 1 network (MLP 40 x 4, tanh). Only the E network
is replaced by 3K + 1 physical parameters. Each is stored as an unconstrained raw
value and mapped into its allowed range, so the optimiser can never leave it:

    E0      = exp(a0)                      > 0
    c_k     = sigmoid(a_c)                 in (0, 1)
    s_k     = S_MAX * sigmoid(a_s)         in (0, 0.95)
    sigma_k = SIG_MIN + (SIG_MAX - SIG_MIN) * sigmoid(a_sig)   in (0.01, 0.15)

Width bounds in FWHM: 0.024 L (below one sensor spacing, 0.025 L) to 0.35 L.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from beam_pinn.model import MLP

S_MAX = 0.95
SIG_MIN, SIG_MAX = 0.01, 0.15
FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class ParamE(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.a0 = nn.Parameter(torch.zeros(()))
        self.a_c = nn.Parameter(torch.zeros(K))
        self.a_s = nn.Parameter(torch.full((K,), _logit(0.1 / S_MAX)))
        self.a_sig = nn.Parameter(torch.zeros(K))

    # ---- physical parameters -------------------------------------------------
    def E0(self) -> torch.Tensor:
        return torch.exp(self.a0)

    def c(self) -> torch.Tensor:
        return torch.sigmoid(self.a_c)

    def s(self) -> torch.Tensor:
        return S_MAX * torch.sigmoid(self.a_s)

    def sig(self) -> torch.Tensor:
        return SIG_MIN + (SIG_MAX - SIG_MIN) * torch.sigmoid(self.a_sig)

    @torch.no_grad()
    def set_physical(self, E0: float, c, s, sig) -> None:
        self.a0.fill_(math.log(E0))
        for k in range(self.K):
            self.a_c[k] = _logit(float(c[k]))
            self.a_s[k] = _logit(float(s[k]) / S_MAX)
            self.a_sig[k] = _logit((float(sig[k]) - SIG_MIN) / (SIG_MAX - SIG_MIN))

    def physical(self) -> dict:
        with torch.no_grad():
            return {"E0": self.E0().item(), "c": self.c().tolist(), "s": self.s().tolist(),
                    "sigma": self.sig().tolist(), "fwhm": (FWHM_FACTOR * self.sig()).tolist()}

    # ---- fields ----------------------------------------------------------------
    def d(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, 1) -> d (n, 1)."""
        if self.K == 0:
            return torch.zeros_like(x)
        u = (x - self.c()) / self.sig()  # (n, K)
        g = self.s() * torch.exp(-0.5 * u**2)
        return 1.0 - torch.prod(1.0 - g, dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.E0() * (1.0 - self.d(x))


class ParamPINN(nn.Module):
    """Same interface as Step 1's BeamPINN (w(x), E(x)), so Step 1's losses apply unchanged."""

    def __init__(self, K: int, w_width: int = 40, w_depth: int = 4):
        super().__init__()
        self.w_net = MLP(w_width, w_depth)
        self.e = ParamE(K)

    @staticmethod
    def _scale(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x - 1.0

    def w(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_net(self._scale(x))

    def E(self, x: torch.Tensor) -> torch.Tensor:
        return self.e(x)


def gaussian_d(x: np.ndarray, c, s, sig) -> np.ndarray:
    """numpy version of the parametric damage profile d = 1 - prod(1 - g_k)."""
    keep = np.ones_like(x, dtype=float)
    for ck, sk, gk in zip(c, s, sig):
        keep *= 1.0 - sk * np.exp(-0.5 * ((x - ck) / gk) ** 2)
    return 1.0 - keep
