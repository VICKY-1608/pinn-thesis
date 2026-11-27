"""Composite loss for the forward plate problem.

    L = l_eq L_eq + l_const L_const + l_bcu L_bcu + l_bct L_bct        (L_const: mixed form only)

As in beam_pinn/losses.py, every residual is first divided by a physical scale so each
term is dimensionless and O(1) for an O(1) relative error; the weight is then
l = 1/eps^2 for a tolerated relative error eps. Scales come from the problem's field
magnitudes s_u, s_v, s_xx, s_yy, s_xy (hatted units, unit length scale):

    eq_x      / (s_xx + s_xy)          eq_y      / (s_xy + s_yy)
    const_k   / s_k                    (k = xx, yy, xy)
    bc_u      / s_u or s_v             bc_t (comp i) / sum_j s_ij |n_j|

Each term is the mean of squared scaled residuals over its points (and components),
so the number of points per term does not change its weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .physics import FieldFn, divergence, evaluate, traction
from .problems import EdgeBC, Problem

TERMS = {"mixed": ("eq", "const", "bc_u", "bc_t"), "displacement": ("eq", "bc_u", "bc_t")}


@dataclass
class LossWeights:
    eq: float = 1.0
    const: float = 1.0
    bc_u: float = 1.0
    bc_t: float = 1.0

    def as_dict(self, form: str) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in TERMS[form]}


@dataclass
class Batch:
    interior: torch.Tensor
    edges: list[tuple[EdgeBC, torch.Tensor, torch.Tensor]] = field(default_factory=list)  # (bc, xy, n)


def sample_batch(problem: Problem, n_interior: int, n_boundary: int, gen: torch.Generator | None,
                 seed: int = 0) -> Batch:
    """n_boundary points in total, split over edges in proportion to their length (min 16 each).
    gen=None gives the fixed, deterministic set used by L-BFGS."""
    total_len = sum(bc.edge.length for bc in problem.bcs)
    edges = []
    for bc in problem.bcs:
        n = max(16, int(round(n_boundary * bc.edge.length / total_len)))
        xy, nrm = bc.edge.sample(n, gen)
        edges.append((bc, xy, nrm))
    return Batch(problem.domain.sample_interior(n_interior, gen, seed), edges)


def _traction_scale(s: dict[str, float], n: torch.Tensor) -> torch.Tensor:
    nx, ny = n[:, 0:1].abs(), n[:, 1:2].abs()
    return torch.cat([s["sxx"] * nx + s["sxy"] * ny, s["sxy"] * nx + s["syy"] * ny], dim=1)


def scaled_residuals(fn: FieldFn, problem: Problem, batch: Batch, form: str) -> dict[str, torch.Tensor]:
    """Per-point scaled residuals: {'eq': (N,2), 'const': (N,3), 'bc_u': (M,), 'bc_t': (K,)}.

    Boundary residuals are grouped per (edge, component); each group gets the same total weight in
    mean(r^2) whatever its number of points (point weight sqrt(N / (G N_g))). Otherwise a short edge,
    such as the hole arc (~9 % of the boundary length), hardly counts. On the MMS square all groups have
    the same size, so the weights are exactly 1 there.

    Interior and boundary points go through the networks in ONE pass (as in beam_pinn),
    which is ~2x faster than one pass per edge."""
    s = problem.scales
    n_int = batch.interior.shape[0]
    xy = torch.cat([batch.interior] + [e[1] for e in batch.edges]).requires_grad_(True)
    e = evaluate(fn, xy, problem.C_field, form)

    r_eq = divergence(e["s"], xy)[:n_int] + problem.body(batch.interior)
    out = {"eq": r_eq / torch.tensor([s["sxx"] + s["sxy"], s["sxy"] + s["syy"]])}
    if form == "mixed":
        out["const"] = (e["s"] - e["s_const"])[:n_int] / torch.tensor([s["sxx"], s["syy"], s["sxy"]])

    bc_u, bc_t = [], []
    u_scale = (s["u"], s["v"])
    disp = torch.cat([e["u"], e["v"]], dim=1)
    i0 = n_int
    for bc, xb, n in batch.edges:
        sl = slice(i0, i0 + xb.shape[0])
        i0 += xb.shape[0]
        target = bc.value(xb)
        trac = traction(e["s"][sl], n)
        t_scale = _traction_scale(s, n)
        for c, kind in enumerate(bc.kind):
            if kind == "u":
                bc_u.append((disp[sl, c] - target[:, c]) / u_scale[c])
            else:
                bc_t.append((trac[:, c] - target[:, c]) / t_scale[:, c])
    out["bc_u"] = _equal_group_weight(bc_u)
    out["bc_t"] = _equal_group_weight(bc_t)
    return out


def _equal_group_weight(groups: list[torch.Tensor]) -> torch.Tensor:
    if not groups:
        return torch.zeros(0)
    n = sum(g.shape[0] for g in groups)
    return torch.cat([g * (n / (len(groups) * g.shape[0])) ** 0.5 for g in groups])


def loss_terms(res: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.pow(2).mean() for k, v in res.items()}


def total_loss(terms: dict[str, torch.Tensor], lambdas: dict[str, float]) -> torch.Tensor:
    return sum(lambdas[k] * terms[k] for k in lambdas)
