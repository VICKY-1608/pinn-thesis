"""Per-run figure and the 6 x 3 summary grid. Same visual style as Step 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from beam_pinn.plotting import BLUE, GRID, INK, INK_2, ORANGE, SURFACE, TERM_COLORS, _style

from .metrics import SUPPORT_ZONE, TAU


def _support_zones(ax):
    for a, b in ((0, SUPPORT_ZONE), (1 - SUPPORT_ZONE, 1)):
        ax.axvspan(a, b, color=GRID, alpha=0.6, lw=0)


def _d_axes(ax, r, legend=True, small=False):
    _support_zones(ax)
    ax.axhline(TAU, color=INK_2, lw=0.8, ls=":")
    ax.axhline(0, color=INK_2, lw=0.6)
    ax.plot(r["x"], r["d_true"], color=INK_2, lw=2, ls="--", label="true")
    ax.plot(r["bx"], r["bd"], color=ORANGE, lw=1.5, marker="o", ms=3 if small else 4,
            label="baseline (FD curvature)")
    ax.plot(r["x"], r["d_pinn"], color=BLUE, lw=2, label="PINN")
    top = max(0.6, float(np.nanmax(np.r_[r["d_true"], r["d_pinn"]])) + 0.05)
    lo = min(-0.2, float(np.nanmin(r["d_pinn"])) - 0.05)
    ax.set_ylim(lo, top)
    ax.set_xlim(0, 1)
    if legend:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")


def plot_run(r: dict, hist, title: str, out: Path) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=SURFACE)
    _style(a, "Deflection w(x)")
    a.plot(r["x"], r["w_true"], color=INK_2, lw=2, ls="--", label="true")
    a.plot(r["sx"], r["sw"], "o", color=ORANGE, ms=5, mec=SURFACE, mew=1, label="noisy data")
    a.plot(r["x"], r["w_pinn"], color=BLUE, lw=2, label="PINN")
    a.set_xlabel("x / L")
    a.legend(frameon=False, fontsize=9, labelcolor=INK)

    _style(b, "Damage d(x) = 1 − E/E₀")
    _d_axes(b, r)
    b.text(0.5, TAU, f" threshold {TAU:.0%}", color=INK_2, fontsize=8, va="bottom")
    b.text(0.005, 0.02, "support\nzone", transform=b.transAxes, color=INK_2, fontsize=8)
    b.set_xlabel("x / L")

    _style(c, "Weighted loss terms")
    for k, v in hist.terms.items():
        c.semilogy(hist.step, v, color=TERM_COLORS[k], lw=2, label=k)
    for s in hist.stage_starts.values():
        c.axvline(s, color=INK_2, lw=0.8, ls=":")
    c.set_xlabel("iteration")
    c.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=4, loc="upper right")

    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_grid(runs: dict, cases, noises, out: Path) -> None:
    """Rows = cases, columns = noise levels; d(x) only."""
    fig, axes = plt.subplots(len(cases), len(noises), figsize=(4.2 * len(noises), 2.5 * len(cases)),
                             facecolor=SURFACE, squeeze=False, sharex=True)
    for i, case in enumerate(cases):
        for j, n in enumerate(noises):
            ax = axes[i, j]
            _style(ax, f"{case.name} · noise {n:.1%}" if n else f"{case.name} · noise 0%")
            ax.title.set_fontsize(10)
            r = runs.get((case.name, n))
            if r is None:
                ax.text(0.5, 0.5, "not run", ha="center", transform=ax.transAxes, color=INK_2)
                continue
            _d_axes(ax, r, legend=(i == 0 and j == 0), small=True)
            if i == len(cases) - 1:
                ax.set_xlabel("x / L")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)
