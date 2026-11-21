"""Analytical (manufactured) solution for a simply supported, variable-stiffness beam.

Governing equation (Euler-Bernoulli, static, nondimensional):

    d^2/dx^2 [ E(x) I  d^2 w/dx^2 ] = q(x),      x in [0, 1]

Simply supported boundary conditions:

    w(0) = w(1) = 0                      (no deflection at the pins)
    M(0) = M(1) = 0,  M = E I w''        (no bending moment at the pins)

Method of manufactured solutions: we *choose* smooth w(x) and E(x) that satisfy the
boundary conditions, then derive the load q(x) symbolically so the PDE holds exactly.
In the inverse problem the PINN only sees q(x) (the known load) and noisy samples of
w(x); E(x) is hidden and must be recovered.

Nondimensionalisation: x = X/L, E = E_phys/E0, w = w_phys * E0 I / (q0 L^4).
This keeps every quantity O(1), which matters a lot for PINN conditioning.
"""

from __future__ import annotations

import math

import sympy as sp
import torch

x_sym = sp.symbols("x", real=True)

# Chosen deflection: fundamental mode plus a small asymmetric 2nd mode.
# w'' = -pi^2 sin(pi x) [1 + 0.4 cos(pi x)] -> never zero inside (0, 1), so the
# bending moment only vanishes at the supports (where the pins force it to).
W_EXPR = sp.sin(sp.pi * x_sym) + sp.Rational(1, 10) * sp.sin(2 * sp.pi * x_sym)

# Hidden stiffness profile: linear grading plus a localised softening/stiffening.
# Min ~0.98, max ~1.64, strictly positive.
E_EXPR = 1 + sp.Rational(1, 2) * x_sym + sp.Rational(1, 4) * sp.sin(3 * sp.pi * x_sym)

I_SECTION = 1.0  # second moment of area (nondimensional)

M_EXPR = E_EXPR * I_SECTION * sp.diff(W_EXPR, x_sym, 2)  # bending moment
Q_EXPR = sp.simplify(sp.diff(M_EXPR, x_sym, 2))  # load that makes the PDE exact

_TORCH_MODULES = [{"sin": torch.sin, "cos": torch.cos, "exp": torch.exp}, "math"]


def _to_torch(expr):
    f = sp.lambdify(x_sym, expr, modules=_TORCH_MODULES)
    return lambda x: f(x) + 0.0 * x  # broadcast constants to x's shape


w_true = _to_torch(W_EXPR)
E_true = _to_torch(E_EXPR)
M_true = _to_torch(M_EXPR)
q_load = _to_torch(Q_EXPR)


def check_boundary_conditions(tol: float = 1e-12) -> None:
    """Assert the manufactured solution satisfies the simply supported BCs."""
    for x0 in (0, 1):
        assert abs(float(W_EXPR.subs(x_sym, x0))) < tol
        assert abs(float(M_EXPR.subs(x_sym, x0))) < tol


if __name__ == "__main__":
    check_boundary_conditions()
    print("w(x) =", W_EXPR)
    print("E(x) =", E_EXPR)
    print("q(x) =", Q_EXPR)
    print("max |q| ~", max(abs(float(Q_EXPR.subs(x_sym, v / 100))) for v in range(101)), "(pi^4 =", math.pi**4, ")")
