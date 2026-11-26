"""Plane-stress residuals via autograd, in hatted (non-dimensional) variables.

Two formulations, selected by `form`:

mixed (Haghighat et al. 2021):  the network outputs u, v, s_xx, s_yy, s_xy.
    equilibrium      r_eq    = div(s_net) + b                         (1st derivatives of s_net)
    constitutive     r_const = s_net - C . eps(u)                     (1st derivatives of u)
    traction BC      r_t     = s_net . n - t_bar
  Only first derivatives appear, so the network never has to represent a 2nd derivative,
  and stresses are outputs rather than derived quantities (useful for SCF extraction).

displacement:  the network outputs u, v only.
    s = C . eps(u)  (constitutive law satisfied exactly),
    equilibrium      r_eq    = div(C eps(u)) + b                      (2nd derivatives of u)
    traction BC      r_t     = (C eps(u)) . n - t_bar

Field functions have the signature  f(xy) -> {"u","v"[, "sxx","syy","sxy"]: (N,1)}.
The same code evaluates the networks and the exact manufactured solution, so the unit
test "residual(exact) ~ 0" checks exactly the operators used in training.
"""

from __future__ import annotations

from typing import Callable

import torch

from .material import StiffnessField

FieldFn = Callable[[torch.Tensor], dict[str, torch.Tensor]]
STRESS = ("sxx", "syy", "sxy")


def grad2(f: torch.Tensor, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(df/dx, df/dy) for pointwise f(xy), as in beam_pinn.physics.d_dx (ones as grad_outputs
    is valid because f_i depends on xy_i only). create_graph keeps it differentiable."""
    g = torch.autograd.grad(f, xy, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    return g[:, 0:1], g[:, 1:2]


def strain(u: torch.Tensor, v: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Voigt strain (e_xx, e_yy, g_xy) with engineering shear, shape (N,3)."""
    u_x, u_y = grad2(u, xy)
    v_x, v_y = grad2(v, xy)
    return torch.cat([u_x, v_y, u_y + v_x], dim=1)


def apply_C(C: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    return torch.einsum("nij,nj->ni", C, eps)


def divergence(s: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """div(sigma) for Voigt stress s = (s_xx, s_yy, s_xy), shape (N,2)."""
    sxx_x, _ = grad2(s[:, 0:1], xy)
    _, syy_y = grad2(s[:, 1:2], xy)
    sxy_x, sxy_y = grad2(s[:, 2:3], xy)
    return torch.cat([sxx_x + sxy_y, sxy_x + syy_y], dim=1)


def traction(s: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """t = sigma . n, shape (N,2)."""
    sxx, syy, sxy = s[:, 0:1], s[:, 1:2], s[:, 2:3]
    nx, ny = n[:, 0:1], n[:, 1:2]
    return torch.cat([sxx * nx + sxy * ny, sxy * nx + syy * ny], dim=1)


def evaluate(fn: FieldFn, xy: torch.Tensor, C_field: StiffnessField, form: str) -> dict[str, torch.Tensor]:
    """Displacements, strain, stress (the one used in equilibrium/traction) and,
    for the mixed form, the constitutive stress C.eps for the constitutive residual."""
    if form not in ("mixed", "displacement"):
        raise ValueError(f"unknown form {form!r}")
    if not xy.requires_grad:
        xy = xy.clone().requires_grad_(True)
    f = fn(xy)
    eps = strain(f["u"], f["v"], xy)
    s_const = apply_C(C_field(xy), eps)
    s = torch.cat([f[k] for k in STRESS], dim=1) if form == "mixed" else s_const
    return {"xy": xy, "u": f["u"], "v": f["v"], "eps": eps, "s": s, "s_const": s_const}


def interior_residuals(fn: FieldFn, xy: torch.Tensor, C_field: StiffnessField,
                       body: Callable[[torch.Tensor], torch.Tensor], form: str) -> dict[str, torch.Tensor]:
    """r_eq (N,2) and, for the mixed form, r_const (N,3). Unscaled (hatted units)."""
    e = evaluate(fn, xy, C_field, form)
    out = {"eq": divergence(e["s"], e["xy"]) + body(e["xy"].detach())}
    if form == "mixed":
        out["const"] = e["s"] - e["s_const"]
    return out


def boundary_values(fn: FieldFn, xy: torch.Tensor, n: torch.Tensor, C_field: StiffnessField,
                    form: str) -> dict[str, torch.Tensor]:
    """Displacement (N,2) and traction (N,2) predicted on boundary points."""
    e = evaluate(fn, xy, C_field, form)
    return {"disp": torch.cat([e["u"], e["v"]], dim=1), "trac": traction(e["s"], n)}
