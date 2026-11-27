"""Problem definitions: domain, stiffness field, body force, boundary conditions, scales.

All quantities are in hatted (non-dimensional) units, see scaling.py.

Boundary conditions are given per edge and per COMPONENT (x, y), each either
'u' (prescribed displacement) or 't' (prescribed traction). That covers Dirichlet,
Neumann and the mixed symmetry conditions of the quarter plate (u = 0, t_y = 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import sympy as sp
import torch

from .geometry import Domain, Edge, QuarterPlateWithHole, Rectangle
from .material import CARBON_EPOXY, Lamina, StiffnessField, constant_field, lamina_stiffness, lekhnitskii_kt_inf
from .physics import FieldFn
from .scaling import Scaling

Vec2Fn = Callable[[torch.Tensor], torch.Tensor]  # xy (N,2) -> (N,2)


@dataclass
class EdgeBC:
    edge: Edge
    kind: tuple[str, str]  # per component: 'u' (displacement) or 't' (traction)
    value: Vec2Fn  # prescribed (u, v) and/or (t_x, t_y) components, hatted units


@dataclass
class Problem:
    name: str
    domain: Domain
    C_field: StiffnessField  # hatted: C / E_ref
    body: Vec2Fn
    bcs: list[EdgeBC]
    scales: dict[str, float]  # characteristic magnitudes of u, v, sxx, syy, sxy (hatted)
    scaling: Scaling
    exact: FieldFn | None = None
    meta: dict = field(default_factory=dict)


def _zeros2(xy: torch.Tensor) -> torch.Tensor:
    return torch.zeros(xy.shape[0], 2, dtype=xy.dtype)


# ---------------------------------------------------------------------------------------
# A. Method of manufactured solutions on the unit square
# ---------------------------------------------------------------------------------------
X, Y = sp.symbols("x y", real=True)

# Chosen displacement field (hatted). Dominant stretch along x (like the hole problem),
# plus non-polynomial terms so that every stress component varies in both directions
# and no edge carries a trivial (zero) BC.
U_EXPR = X / 2 + X * Y / 10 + sp.sin(sp.pi * X) * sp.sin(sp.pi * Y) / 5
V_EXPR = -Y / 10 + sp.sin(sp.pi * X / 2) * sp.cos(sp.pi * Y) / 2

_TORCH = [{"sin": torch.sin, "cos": torch.cos, "exp": torch.exp}, "math"]


def _to_torch(expr) -> Callable[[torch.Tensor], torch.Tensor]:
    f = sp.lambdify((X, Y), expr, modules=_TORCH)
    return lambda xy: f(xy[:, 0:1], xy[:, 1:2]) + 0.0 * xy[:, 0:1]


def mms_symbolic(C: sp.Matrix):
    """Strains, stresses and the body force b = -div(sigma) for the chosen (u, v)."""
    eps = sp.Matrix([sp.diff(U_EXPR, X), sp.diff(V_EXPR, Y), sp.diff(U_EXPR, Y) + sp.diff(V_EXPR, X)])
    s = C * eps
    bx = -(sp.diff(s[0], X) + sp.diff(s[2], Y))
    by = -(sp.diff(s[2], X) + sp.diff(s[1], Y))
    return eps, s, (bx, by)


def mms_problem(lamina: Lamina = CARBON_EPOXY, theta: float = 0.0) -> Problem:
    scaling = Scaling(L=1.0, sigma0=lamina.E1, E_ref=lamina.E1)  # u_ref = 1: MMS lives in hat units
    C_hat = scaling.C_hat(lamina_stiffness(lamina, theta))
    C_sym = sp.Matrix(3, 3, [sp.Float(float(c), 17) for c in C_hat.reshape(-1)])
    _, s_sym, (bx, by) = mms_symbolic(C_sym)

    fns = {"u": _to_torch(U_EXPR), "v": _to_torch(V_EXPR),
           "sxx": _to_torch(s_sym[0]), "syy": _to_torch(s_sym[1]), "sxy": _to_torch(s_sym[2])}
    bx_f, by_f = _to_torch(bx), _to_torch(by)

    def exact(xy):
        return {k: f(xy) for k, f in fns.items()}

    def body(xy):
        return torch.cat([bx_f(xy), by_f(xy)], dim=1)

    def disp(xy):
        return torch.cat([fns["u"](xy), fns["v"](xy)], dim=1)

    def trac_x(xy):  # n = (+1, 0): t = (s_xx, s_xy)
        return torch.cat([fns["sxx"](xy), fns["sxy"](xy)], dim=1)

    def trac_y(xy):  # n = (0, +1): t = (s_xy, s_yy)
        return torch.cat([fns["sxy"](xy), fns["syy"](xy)], dim=1)

    dom = Rectangle()
    bcs = [
        EdgeBC(dom.edges["left"], ("u", "u"), disp),
        EdgeBC(dom.edges["bottom"], ("u", "u"), disp),
        EdgeBC(dom.edges["right"], ("t", "t"), trac_x),
        EdgeBC(dom.edges["top"], ("t", "t"), trac_y),
    ]
    # Field scales = RMS of the exact fields. In a real forward problem these would be
    # engineering estimates; they only set the output/residual normalisation.
    _, _, _, xy = dom.grid(101)
    ex = exact(xy)
    scales = {k: ex[k].pow(2).mean().sqrt().item() for k in ex}
    return Problem(
        name="mms", domain=dom, C_field=constant_field(C_hat), body=body, bcs=bcs, scales=scales,
        scaling=scaling, exact=exact,
        meta={"lamina": lamina.__dict__, "theta_deg": theta, "C_hat": C_hat.tolist(),
              "u": str(U_EXPR), "v": str(V_EXPR), "bcs": "left/bottom: u,v Dirichlet; right/top: traction"},
    )


# ---------------------------------------------------------------------------------------
# B. Orthotropic plate with a central circular hole under uniaxial tension (quarter model)
# ---------------------------------------------------------------------------------------
def hole_problem(lamina: Lamina, theta: float = 0.0, W: float = 1.0, H: float = 1.0, R: float = 0.2,
                 hole_frac: float = 0.0, hole_band: float = 0.2, hole_grading: float = 1.0) -> Problem:
    """Full plate 2W x 2H with hole radius R, far-field traction sigma0 on x = +-W.

    Hatted units: L = W (half-width), sigma0 = applied traction, E_ref = E1. Symmetry about
    both axes holds for theta = 0 (orthotropic axes aligned with the plate), so the quarter
    [0,W]x[0,H] is modelled with u = 0, t_y = 0 on x = 0 and v = 0, t_x = 0 on y = 0.
    """
    if theta % 90 != 0:
        raise ValueError("quarter-symmetry model is only valid for theta = 0 or 90 deg")
    scaling = Scaling(L=W, sigma0=1.0, E_ref=lamina.E1)  # stresses in units of sigma0
    C_hat = scaling.C_hat(lamina_stiffness(lamina, theta))
    dom = QuarterPlateWithHole(1.0, H / W, R / W, hole_frac, hole_band / W, hole_grading)

    def applied(xy):
        t = _zeros2(xy)
        t[:, 0] = 1.0
        return t

    bcs = [
        EdgeBC(dom.edges["left"], ("u", "t"), _zeros2),
        EdgeBC(dom.edges["bottom"], ("t", "u"), _zeros2),
        EdgeBC(dom.edges["right"], ("t", "t"), applied),
        EdgeBC(dom.edges["top"], ("t", "t"), _zeros2),
        EdgeBC(dom.edges["hole"], ("t", "t"), _zeros2),
    ]
    # Engineering estimates of the field magnitudes (hatted): remote stretch u ~ x * sigma0/E1,
    # contraction v ~ -nu12 y; s_xx ~ 1 (up to K_T near the hole); s_yy, s_xy are hole-induced, O(0.3).
    scales = {"u": 1.0, "v": lamina.nu12, "sxx": 1.0, "syy": 0.3, "sxy": 0.3}
    return Problem(
        name="hole", domain=dom, C_field=constant_field(C_hat), body=_zeros2, bcs=bcs, scales=scales,
        scaling=scaling, exact=None,
        meta={"lamina": lamina.__dict__, "theta_deg": theta, "C_hat": C_hat.tolist(), "W": W, "H": H, "R": R,
              "d_over_W": R / W, "K_T_inf_lekhnitskii": lekhnitskii_kt_inf(lamina)},
    )
