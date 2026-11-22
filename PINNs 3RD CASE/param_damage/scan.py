"""Starting values for the damage parameters (no ground truth used).

The PINN loss is non-convex in the damage location c: a narrow Gaussian only sends
gradient to c from points near its current position, so a bad start stays bad.
So, after the w-only warm-up, the w network is frozen and a grid of candidate
damages is scored, and Adam starts from the best one.

Score. The beam is simply supported and statically determinate. The PDE (E I w'')'' = q
with the BCs M(0) = M(1) = 0 fixes the bending moment, M(x) = q0 x (x - 1) / 2.
That is exactly the information in the PINN's PDE + BC loss (and the baseline uses
the same M). So a candidate E is scored by how well it closes  E(x) I w''(x) = M(x)
with the warm-up w''. This needs only the 2nd derivative of w, not the noisier 4th.
For a given damage shape g(x) = 1 - d(x) the best E0 is linear least squares, so
only (c, s, sigma) are gridded.

K damages are placed greedily (one at a time, the others fixed), followed by one
pass that re-places each damage with the others fixed.
"""

from __future__ import annotations

import numpy as np
import torch

from beam_damage.cases import I_SECTION, Case

from .model import S_MAX, SIG_MAX, SIG_MIN, gaussian_d

C_GRID = np.round(np.arange(0.02, 0.981, 0.02), 4)
S_GRID = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7])
SIG_GRID = np.array([0.015, 0.03, 0.06, 0.1])
E0_RANGE = (0.2, 5.0)


def warmup_curvature(w_fn, x: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor(x).unsqueeze(1).requires_grad_(True)
    w = w_fn(xt)
    w_x = torch.autograd.grad(w, xt, torch.ones_like(w), create_graph=True)[0]
    w_xx = torch.autograd.grad(w_x, xt, torch.ones_like(w_x))[0]
    return w_xx.squeeze(1).detach().numpy()


def _candidates():
    c, s, g = np.meshgrid(C_GRID, S_GRID, SIG_GRID, indexing="ij")
    return c.ravel(), s.ravel(), g.ravel()


def _score(x, w2, M, d_fixed, cand_d):
    """cand_d (n, m): candidate damage profiles added to d_fixed (n,). -> (loss (m,), E0 (m,))."""
    a = (1.0 - d_fixed[:, None]) * (1.0 - cand_d) * I_SECTION * w2[:, None]  # product form, as model.py
    E0 = (a * M[:, None]).sum(0) / np.maximum((a * a).sum(0), 1e-300)
    E0 = np.clip(E0, *E0_RANGE)
    r = E0 * a - M[:, None]
    return (r**2).mean(0) / (M**2).mean(), E0


def scan_init(w_fn, K: int, x_lo: float = 0.02, x_hi: float = 0.98, n: int = 481) -> dict:
    """Greedy grid search for (E0, c_k, s_k, sigma_k). Evaluated over the sensor range only
    (the warm-up network is extrapolating outside it)."""
    x = np.linspace(x_lo, x_hi, n)
    w2 = warmup_curvature(w_fn, x)
    M = Case.M(x)
    cc, ss, gg = _candidates()
    prof = ss[None, :] * np.exp(-0.5 * ((x[:, None] - cc[None, :]) / gg[None, :]) ** 2)  # (n, m)

    spots = []  # list of (c, s, sig)

    def d_of(sp):
        return gaussian_d(x, [p[0] for p in sp], [p[1] for p in sp], [p[2] for p in sp])

    loss0, E00 = _score(x, w2, M, np.zeros_like(x), np.zeros((n, 1)))
    best = {"loss": float(loss0[0]), "E0": float(E00[0])}

    def place(others):
        loss, E0 = _score(x, w2, M, d_of(others), prof)
        i = int(np.argmin(loss))
        return (float(cc[i]), float(ss[i]), float(gg[i])), float(loss[i]), float(E0[i])

    for _ in range(K):
        sp, loss, E0 = place(spots)
        spots.append(sp)
        best = {"loss": loss, "E0": E0}
    if K > 1:
        for k in range(K):
            others = spots[:k] + spots[k + 1:]
            sp, loss, E0 = place(others)
            spots[k] = sp
            best = {"loss": loss, "E0": E0}

    c = [min(max(sp[0], 1e-3), 1 - 1e-3) for sp in spots]
    s = [min(sp[1], S_MAX - 1e-3) for sp in spots]
    g = [min(max(sp[2], SIG_MIN + 1e-4), SIG_MAX - 1e-4) for sp in spots]
    return {"E0": best["E0"], "c": c, "s": s, "sigma": g, "score": best["loss"], "score_K0": float(loss0[0])}
