"""Result figure: w fit, E identification, loss history, E error history."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .analytical import E_true, M_true, w_true
from .data import Measurements
from .model import BeamPINN
from .train import History

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TERM_COLORS = {"data": BLUE, "pde": ORANGE, "bc": AQUA, "reg": YELLOW}


def _style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def plot_results(model: BeamPINN, meas: Measurements, hist: History, out: Path, weak_frac: float = 0.1) -> dict:
    xs = torch.linspace(0, 1, 501).unsqueeze(1)
    with torch.no_grad():
        w_pred, E_pred = model.w(xs), model.E(xs)
        w_t, E_t, M_t = w_true(xs), E_true(xs), M_true(xs)
    x = xs.squeeze().numpy()
    weak = (M_t.abs() < weak_frac * M_t.abs().max()).squeeze().numpy()  # |M| small -> E poorly observable

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURFACE)
    (a, b), (c, d) = axes

    _style(a, "Deflection w(x)")
    a.plot(x, w_t.squeeze(), color=INK_2, lw=2, ls="--", label="true")
    a.plot(meas.x.squeeze(), meas.w_obs.squeeze(), "o", color=ORANGE, ms=5, mec=SURFACE, mew=1,
           label=f"noisy data (σ = {meas.sigma:.3g})")
    a.plot(x, w_pred.squeeze(), color=BLUE, lw=2, label="PINN")
    a.set_xlabel("x / L")
    a.set_ylabel("w (nondim.)")
    a.legend(frameon=False, fontsize=9, labelcolor=INK)

    _style(b, "Young's modulus E(x): predicted vs true")
    b.fill_between(x, 0, 1, where=weak, transform=b.get_xaxis_transform(), color=GRID, alpha=0.7, lw=0,
                   label=f"|M| < {weak_frac:.0%} max (weakly identifiable)")
    b.plot(x, E_t.squeeze(), color=INK_2, lw=2, ls="--", label="true")
    b.plot(x, E_pred.squeeze(), color=BLUE, lw=2, label="PINN")
    b.set_xlabel("x / L")
    b.set_ylabel("E / E₀")
    b.legend(frameon=False, fontsize=9, labelcolor=INK)

    _style(c, "Weighted loss terms")
    steps = hist.step
    for k, vals in hist.terms.items():
        c.semilogy(steps, vals, color=TERM_COLORS[k], lw=2, label=k)
    for name, s in hist.stage_starts.items():
        c.axvline(s, color=INK_2, lw=0.8, ls=":")
        c.text(s, 1.0, f" {name}", transform=c.get_xaxis_transform(), va="top", fontsize=8, color=INK_2)
    c.set_xlabel("iteration")
    c.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=4, loc="lower left")

    _style(d, "Relative L2 error of E (diagnostic, uses ground truth)")
    d.semilogy(steps, hist.e_rel_l2, color=BLUE, lw=2)
    for s in hist.stage_starts.values():
        d.axvline(s, color=INK_2, lw=0.8, ls=":")
    d.set_xlabel("iteration")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)

    rel = lambda p, t: ((p - t).norm() / t.norm()).item()
    inner = torch.from_numpy(~weak)
    return {
        "w_rel_l2": rel(w_pred, w_t),
        "E_rel_l2": rel(E_pred, E_t),
        "E_rel_l2_identifiable_region": rel(E_pred[inner], E_t[inner]),
        "E_max_abs_err": (E_pred - E_t).abs().max().item(),
    }
