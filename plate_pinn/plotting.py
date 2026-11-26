"""Figures: reference vs PINN contours with pointwise error maps, loss-component history,
SCF convergence. Style constants are shared with beam_pinn.plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from beam_pinn.plotting import BLUE, GRID, INK, INK_2, ORANGE, SURFACE, AQUA, YELLOW, _style

TERM_COLORS = {"eq": BLUE, "const": ORANGE, "bc_u": AQUA, "bc_t": YELLOW}
FIELD_COLORS = {"u": BLUE, "v": ORANGE, "sxx": AQUA, "syy": YELLOW, "sxy": "#8a5cd6"}
LABELS = {"u": "u", "v": "v", "sxx": "σxx", "syy": "σyy", "sxy": "σxy"}


def _clean(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_fields(X, Y, mask, ref: dict, pred: dict, out: Path, ref_label: str = "exact",
                names=("u", "v", "sxx", "syy", "sxy"), title: str = "") -> None:
    """3 rows (reference, PINN, |error| / max|reference|) x one column per field.
    ref/pred values are (n, n) arrays on the grid (NaN outside the domain)."""
    fig, axes = plt.subplots(3, len(names), figsize=(3.2 * len(names), 9.0), facecolor=SURFACE)
    for j, k in enumerate(names):
        r = np.where(mask, ref[k], np.nan)
        p = np.where(mask, pred[k], np.nan)
        lo, hi = np.nanmin(r), np.nanmax(r)
        levels = np.linspace(lo, hi, 41) if hi > lo else 41
        scale = np.nanmax(np.abs(r))
        err = np.abs(p - r) / scale
        for i, (field, lab) in enumerate(((r, ref_label), (p, "PINN"))):
            ax = axes[i, j]
            cs = ax.contourf(X, Y, field, levels=levels, cmap="viridis", extend="both")
            fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7, colors=INK_2)
            ax.set_title(f"{LABELS[k]}  {lab}", loc="left", fontsize=10, color=INK)
            _clean(ax)
        ax = axes[2, j]
        cs = ax.contourf(X, Y, err, levels=41, cmap="magma")
        fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03, format="%.0e").ax.tick_params(labelsize=7, colors=INK_2)
        ax.set_title(f"|error| / max|{LABELS[k]}|   (max {np.nanmax(err):.1e})", loc="left", fontsize=9, color=INK)
        _clean(ax)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_history(hist, out: Path, title: str = "") -> None:
    has_err = bool(hist.errors)
    adaptive = any(len(set(v)) > 1 for v in hist.lambdas.values())
    ncol = 1 + has_err + adaptive
    fig, axes = plt.subplots(1, ncol, figsize=(5.5 * ncol, 4.2), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    steps = hist.step

    def stages(ax):
        for name, s in hist.stage_starts.items():
            ax.axvline(s, color=INK_2, lw=0.8, ls=":")
            ax.text(s, 1.0, f" {name}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=INK_2)

    ax = axes[0]
    _style(ax, "Loss components (unweighted, scaled)")
    for k, v in hist.terms.items():
        ax.semilogy(steps, v, color=TERM_COLORS[k], lw=1.8, label=k)
    stages(ax)
    ax.set_xlabel("iteration")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    i = 1
    if has_err:
        ax = axes[i]
        i += 1
        _style(ax, "Relative L2 error vs reference")
        for k, v in hist.errors.items():
            if k.endswith("_C"):
                continue
            ax.semilogy(steps, v, color=FIELD_COLORS[k], lw=1.8, label=LABELS[k])
        ax.axhline(1e-2, color=INK_2, lw=0.8, ls="--")
        stages(ax)
        ax.set_xlabel("iteration")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    if adaptive:
        ax = axes[i]
        _style(ax, "Loss weights λ")
        for k, v in hist.lambdas.items():
            ax.semilogy(steps, v, color=TERM_COLORS[k], lw=1.8, label=k)
        stages(ax)
        ax.set_xlabel("iteration")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_scf_convergence(fe_h, fe_scf, pinn_n=None, pinn_scf=None, kt_inf=None, out: Path | None = None,
                         title: str = "") -> None:
    """Left: FE SCF vs element size at the hole. Right: PINN SCF vs collocation count."""
    ncol = 2 if pinn_n is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.5 * ncol, 4.2), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    ax = axes[0]
    _style(ax, "FE: SCF vs element size at hole edge")
    ax.semilogx(fe_h, fe_scf, "o-", color=INK, lw=1.8, label="FE (P2)")
    if kt_inf is not None:
        ax.axhline(kt_inf, color=INK_2, ls=":", lw=1, label=f"Lekhnitskii K∞ = {kt_inf:.2f} (infinite plate)")
    ax.invert_xaxis()
    ax.set_xlabel("h at hole / R")
    ax.set_ylabel("K_T = σxx(0, R) / σ0")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    if pinn_n is not None:
        ax = axes[1]
        _style(ax, "PINN: SCF vs collocation density")
        ax.semilogx(pinn_n, pinn_scf, "o-", color=BLUE, lw=1.8, label="PINN")
        ax.axhline(fe_scf[-1], color=INK, ls="--", lw=1, label=f"FE finest = {fe_scf[-1]:.3f}")
        ax.set_xlabel("interior collocation points")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)
