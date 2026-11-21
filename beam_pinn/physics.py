"""Euler-Bernoulli beam residual computed with autograd."""

from __future__ import annotations

from typing import Callable

import torch

Field = Callable[[torch.Tensor], torch.Tensor]


def d_dx(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dy/dx for pointwise y(x).

    create_graph=True keeps the derivative itself differentiable, so we can (a) take
    the next derivative and (b) backpropagate the loss to the network weights.
    grad_outputs=ones is valid because y_i depends only on x_i (no cross-talk
    between collocation points), so the vector-Jacobian product is the diagonal.
    """
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def beam_fields(w_fn: Field, E_fn: Field, x: torch.Tensor, I: float = 1.0) -> dict[str, torch.Tensor]:
    """Deflection, curvature, moment and its 2nd derivative at points x.

    We differentiate the *moment* M = E I w'' twice rather than expanding the
    product rule by hand:  (E w'')'' = E'' w'' + 2 E' w''' + E w''''.
    Autograd applies that product rule for us, and crucially it differentiates
    through the E network too, which is how the PDE loss sends gradient to E.
    """
    if not x.requires_grad:
        x = x.clone().requires_grad_(True)
    w = w_fn(x)
    w_x = d_dx(w, x)  # slope
    w_xx = d_dx(w_x, x)  # curvature
    E = E_fn(x)
    M = E * I * w_xx  # bending moment
    M_x = d_dx(M, x)  # shear force
    M_xx = d_dx(M_x, x)  # distributed load
    return {"x": x, "w": w, "w_xx": w_xx, "E": E, "M": M, "M_xx": M_xx}


def pde_residual(w_fn: Field, E_fn: Field, x: torch.Tensor, q_fn: Field, I: float = 1.0) -> torch.Tensor:
    """r(x) = (E I w'')'' - q.  Zero everywhere for the true (w, E)."""
    f = beam_fields(w_fn, E_fn, x, I)
    return f["M_xx"] - q_fn(f["x"].detach())
