"""Composite PINN loss for the inverse beam problem.

    L = l_data * L_data + l_pde * L_pde + l_bc * L_bc + l_reg * L_reg

Every term is first made *dimensionless and O(1)* by dividing by a physical scale,
then weighted. The scales below make the weights interpretable: each weight is
1 / (tolerance)^2 for that piece of knowledge, i.e. the loss is a negative
log-likelihood with one Gaussian error model per information source.
See README.md for the full discussion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import Measurements
from .model import BeamPINN
from .physics import beam_fields, d_dx


@dataclass
class LossWeights:
    data: float = 1.0  # data term is already scaled by the noise variance
    pde: float = 1.0e3  # = 1/eps^2, eps ~ 3 % relative model tolerance
    bc: float = 1.0e3  # same tolerance: BCs are physics too
    reg: float = 1.0e-2  # chosen by sweep (1e-3: 22 %, 1e-2: 14 %, 1e-1: 15 % E error at 1 % noise)


@dataclass
class Scales:
    sigma: float  # sensor noise std       -> data residual scale
    q: float  # RMS load               -> PDE residual scale
    w: float  # peak deflection        -> displacement BC scale
    M: float  # q_max L^2 / 8          -> moment BC scale

    @classmethod
    def from_problem(cls, meas: Measurements, q_fn, n: int = 1001) -> "Scales":
        xs = torch.linspace(0, 1, n).unsqueeze(1)
        q = q_fn(xs)
        return cls(
            sigma=meas.sigma,
            q=q.pow(2).mean().sqrt().item(),
            w=meas.w_obs.abs().max().item(),
            # max moment of a simply supported beam under uniform load q_max: q L^2 / 8
            M=q.abs().max().item() / 8.0,
        )


def loss_terms(
    model: BeamPINN,
    meas: Measurements,
    x_col: torch.Tensor,
    q_fn,
    scales: Scales,
    I: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Unweighted, normalised loss terms (each ~O(1) or below at a good fit)."""
    # 1) Data misfit, in units of noise variance. A perfect, non-overfitting fit
    #    gives L_data ~ 1 (chi-square per sample), *not* 0.
    L_data = ((model.w(meas.x) - meas.w_obs) / scales.sigma).pow(2).mean()

    # Collocation and boundary points share one autograd graph (one pass, not two).
    n = x_col.shape[0]
    x_bc = torch.tensor([[0.0], [1.0]], dtype=x_col.dtype)
    f = beam_fields(model.w, model.E, torch.cat([x_col, x_bc]), I)

    # 2) Physics residual (E I w'')'' - q, relative to the load magnitude.
    r = f["M_xx"][:n] - q_fn(f["x"][:n].detach())
    L_pde = (r / scales.q).pow(2).mean()

    # 3) Simply supported BCs: w = 0 and M = E I w'' = 0 at x = 0 and x = 1.
    L_bc = (f["w"][n:] / scales.w).pow(2).mean() + (f["M"][n:] / scales.M).pow(2).mean()

    # 4) Smoothness prior on E (H1 seminorm, mean |E'|^2). Only decisive where the
    #    PDE is blind to E (near the supports, where M -> 0).
    E_x = d_dx(f["E"], f["x"])[:n]
    L_reg = E_x.pow(2).mean()

    return {"data": L_data, "pde": L_pde, "bc": L_bc, "reg": L_reg}


def total_loss(terms: dict[str, torch.Tensor], w: LossWeights, active: tuple[str, ...]) -> torch.Tensor:
    return sum(getattr(w, k) * terms[k] for k in active)
