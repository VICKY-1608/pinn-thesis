"""Plate PINN: one tanh MLP per output field (Haghighat et al. 2021 use separate networks).

    mixed:        (x, y) -> u, v, s_xx, s_yy, s_xy
    displacement: (x, y) -> u, v

Inputs are mapped from the domain's bounding box to [-1, 1]^2 (as beam_pinn does for x).
Outputs are multiplied by the problem's field scales, so each network only has to
produce O(1) values even when, e.g., s_xy is 30x smaller than s_xx (carbon/epoxy).

Options (all off by default; used in the test-B ablation):
* features="fourier": random Fourier feature embedding [z, sin(2 pi B z), cos(2 pi B z)], B ~ N(0, sigma^2)
  (Tancik et al. 2020), shared by all field networks.
* hard_bc="quarter_hole" (mixed form, quarter plate with hole): every BC holds exactly by construction,
  see QuarterHoleHardBC.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from beam_pinn.model import MLP

from .physics import STRESS


def output_names(form: str) -> tuple[str, ...]:
    return ("u", "v") + (STRESS if form == "mixed" else ())


class FourierFeatures(nn.Module):
    def __init__(self, m: int = 32, sigma: float = 1.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", sigma * torch.randn(2, m, generator=g, dtype=torch.float64).to(torch.get_default_dtype()))
        self.out_dim = 2 + 2 * m

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        p = 2.0 * math.pi * z @ self.B
        return torch.cat([z, torch.sin(p), torch.cos(p)], dim=1)


def _smoothstep5(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return t**3 * (10 - 15 * t + 6 * t**2)


class QuarterHoleHardBC:
    """Exact BCs for the quarter plate [0,W]x[0,H] minus r < R, unit traction on x = W (hatted units).

    u = x N_u, v = y N_v                                   (symmetry: u = 0 on x = 0, v = 0 on y = 0)
    Cartesian stresses (exact on the outer edges):
        sxx_c = 1 + (W - x)/W N_a,  syy_c = (H - y)/H N_b,  sxy_c = 16 x y (W - x)(H - y)/(W H)^2 N_c
    Polar stresses (exact on the hole, r = R):
        s_rr = d N_d,  s_rt = d sin(t) cos(t) N_e,  s_tt = N_f,   d = (r - R)/R
    blended as s = w s_polar + (1 - w) s_cart, w = 1 - smoothstep((r - R)/(rho - R)) with rho = min(W, H):
    w = 1 on the hole and 0 on the top/right edges, and both parts give s_xy = 0 on x = 0 and y = 0, so the
    traction BCs (linear in s) hold exactly everywhere. The stress networks output 2 values each:
    sxx -> (N_a, N_d), syy -> (N_b, N_f), sxy -> (N_c, N_e).
    """

    def __init__(self, W: float, H: float, R: float):
        self.W, self.H, self.R, self.rho = W, H, R, min(W, H)

    def __call__(self, xy: torch.Tensor, raw: dict[str, torch.Tensor], sc: dict[str, float]) -> dict[str, torch.Tensor]:
        x, y = xy[:, 0:1], xy[:, 1:2]
        W, H, R = self.W, self.H, self.R
        out = {"u": x * raw["u"], "v": y * raw["v"]}
        sxx_c = 1.0 + (W - x) / W * raw["sxx"][:, 0:1]
        syy_c = (H - y) / H * raw["syy"][:, 0:1]
        sxy_c = 16.0 * x * y * (W - x) * (H - y) / (W * H) ** 2 * raw["sxy"][:, 0:1]
        r = torch.sqrt(x**2 + y**2)
        c, s = x / r, y / r
        d = (r - R) / R
        s_rr = d * raw["sxx"][:, 1:2]
        s_rt = d * s * c * raw["sxy"][:, 1:2] * (sc["sxx"] / sc["sxy"])
        s_tt = raw["syy"][:, 1:2] * (sc["sxx"] / sc["syy"])
        sxx_p = s_rr * c**2 + s_tt * s**2 - 2 * s_rt * s * c
        syy_p = s_rr * s**2 + s_tt * c**2 + 2 * s_rt * s * c
        sxy_p = (s_rr - s_tt) * s * c + s_rt * (c**2 - s**2)
        w = 1.0 - _smoothstep5((r - R) / (self.rho - R))
        out["sxx"] = w * sxx_p + (1 - w) * sxx_c
        out["syy"] = w * syy_p + (1 - w) * syy_c
        out["sxy"] = w * sxy_p + (1 - w) * sxy_c
        return out


class PlatePINN(nn.Module):
    def __init__(self, form: str, bbox: tuple[float, float, float, float], scales: dict[str, float],
                 width: int = 40, depth: int = 4, features: str = "none", fourier_m: int = 32,
                 fourier_sigma: float = 1.0, hard_bc: QuarterHoleHardBC | None = None, seed: int = 0):
        super().__init__()
        self.form = form
        self.names = output_names(form)
        if hard_bc is not None and form != "mixed":
            raise ValueError("hard_bc is implemented for the mixed form only")
        self.embed = FourierFeatures(fourier_m, fourier_sigma, seed) if features == "fourier" else None
        in_dim = self.embed.out_dim if self.embed is not None else 2
        self.hard_bc = hard_bc
        out = {k: (2 if hard_bc is not None and k in STRESS else 1) for k in self.names}
        self.nets = nn.ModuleDict({k: MLP(width, depth, in_dim=in_dim, out_dim=out[k]) for k in self.names})
        self.scales = {k: float(scales[k]) for k in self.names}
        x0, x1, y0, y1 = bbox
        self.register_buffer("lo", torch.tensor([x0, y0]))
        self.register_buffer("hi", torch.tensor([x1, y1]))
        self.register_buffer("out_scale", torch.tensor([float(scales[k]) for k in self.names]))

    def forward(self, xy: torch.Tensor) -> dict[str, torch.Tensor]:
        z = 2.0 * (xy - self.lo) / (self.hi - self.lo) - 1.0
        if self.embed is not None:
            z = self.embed(z)
        raw = {k: self.out_scale[i] * self.nets[k](z) for i, k in enumerate(self.names)}
        return raw if self.hard_bc is None else self.hard_bc(xy, raw, self.scales)
