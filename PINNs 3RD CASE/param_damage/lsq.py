"""Reference: the same parametric model fitted WITHOUT a network.

For a given (E0, c, s, sigma) the deflection is computed directly: w'' = M / (E I)
integrated twice on a 4001-point grid with w(0) = w(1) = 0 (as in Step 2's cases.py).
Then scipy's bounded least squares fits the 3K + 1 parameters to the sensors,
from several starting points. This shows what the parametric model can do with
these data when nothing but the optimiser can go wrong. It is the upper bound
for the parametric PINN. Same information: known load, BCs and sigma, unknown E0.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from beam_damage.cases import I_SECTION, Case

from .model import S_MAX, SIG_MAX, SIG_MIN, gaussian_d

XG = np.linspace(0.0, 1.0, 4001)
MG = Case.M(XG)
E0_BOUNDS = (0.2, 5.0)


def forward_w(p: np.ndarray, K: int, x: np.ndarray) -> np.ndarray:
    E0, c, s, g = p[0], p[1:1 + K], p[1 + K:1 + 2 * K], p[1 + 2 * K:]
    E = E0 * (1.0 - gaussian_d(XG, c, s, g))
    k = MG / (E * I_SECTION)
    h = XG[1] - XG[0]
    slope = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) * h / 2)])
    w0 = np.concatenate([[0.0], np.cumsum((slope[1:] + slope[:-1]) * h / 2)])
    return np.interp(x, XG, w0 - w0[-1] * XG)


def _bounds(K):
    lo = [E0_BOUNDS[0]] + [0.0] * K + [0.0] * K + [SIG_MIN] * K
    hi = [E0_BOUNDS[1]] + [1.0] * K + [S_MAX] * K + [SIG_MAX] * K
    return np.array(lo), np.array(hi)


def _fit(x, w_obs, sig, K, starts):
    lo, hi = _bounds(K)
    best = None
    for p0 in starts:
        p0 = np.clip(np.asarray(p0, float), lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda p: (forward_w(p, K, x) - w_obs) / sig, p0, bounds=(lo, hi),
                          x_scale="jac", max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    return best


def fit_lsq(x: np.ndarray, w_obs: np.ndarray, sig: float, K: int, prev: np.ndarray | None = None) -> dict:
    """K = 1: 10 x 2 starts over (c, sigma). K = 2: all pairs of 5 positions, plus the
    K = 1 answer with a second damage started at 10 positions."""
    starts = []
    cs = np.arange(0.05, 0.96, 0.1)
    if K == 1:
        starts = [[1.0, c, 0.3, g] for c in cs for g in (0.03, 0.08)]
    elif K == 2:
        pos = [0.1, 0.3, 0.5, 0.7, 0.9]
        starts = [[1.0, a, b, 0.2, 0.2, 0.04, 0.04] for i, a in enumerate(pos) for b in pos[i + 1:]]
        if prev is not None:
            E0, c1, s1, g1 = prev
            starts += [[E0, c1, c2, s1, 0.1, g1, 0.04] for c2 in cs if abs(c2 - c1) > 0.05]
    r = _fit(x, w_obs, sig, K, starts)
    p = r.x
    chi2 = float(2 * r.cost)  # sum of squared normalised residuals
    return {"K": K, "p": p.tolist(), "E0": float(p[0]), "c": p[1:1 + K].tolist(), "s": p[1 + K:1 + 2 * K].tolist(),
            "sigma": p[1 + 2 * K:].tolist(), "chi2_sum": chi2, "n_starts": len(starts)}
