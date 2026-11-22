"""Figures for Step 3. Same palette and style as Steps 1 and 2.

Colours (identity, fixed for every figure):
    true d            ink-2, dashed
    parametric PINN   blue     (this step)
    H1 PINN (Step 2)  aqua
    curvature baseline orange
    parametric LSQ    yellow   (no network, reference)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from beam_damage.metrics import SUPPORT_ZONE, TAU
from beam_pinn.plotting import AQUA, BLUE, GRID, INK, INK_2, ORANGE, SURFACE, TERM_COLORS, YELLOW, _style

METHOD_COLORS = {"param_pinn": BLUE, "h1_pinn": AQUA, "baseline": ORANGE, "param_lsq": YELLOW}
METHOD_LABELS = {"param_pinn": "parametric PINN", "h1_pinn": "H1 PINN (Step 2)",
                 "baseline": "baseline (FD curvature)", "param_lsq": "parametric LSQ (no network)"}


def _support_zones(ax):
    for a, b in ((0, SUPPORT_ZONE), (1 - SUPPORT_ZONE, 1)):
        ax.axvspan(a, b, color=GRID, alpha=0.6, lw=0)


def _ylim(ax, curves):
    vals = np.concatenate([np.asarray(c, float).ravel() for c in curves])
    vals = vals[np.isfinite(vals)]
    ax.set_ylim(min(-0.2, vals.min() - 0.05), max(0.6, vals.max() + 0.05))


def plot_run(r: dict, hist, title: str, out: Path) -> None:
    """r: fields dict of one (case, noise, seed) run."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=SURFACE)
    _style(a, "Deflection w(x)")
    a.plot(r["x"], r["w_true"], color=INK_2, lw=2, ls="--", label="true")
    a.plot(r["sx"], r["sw"], "o", color=ORANGE, ms=5, mec=SURFACE, mew=1, label="noisy data")
    a.plot(r["x"], r["w_pinn"], color=BLUE, lw=2, label=f"parametric PINN (K = {int(r['K_pinn'])})")
    a.set_xlabel("x / L")
    a.legend(frameon=False, fontsize=9, labelcolor=INK)

    _style(b, "Damage d(x) = 1 − E/Ê₀")
    _support_zones(b)
    b.axhline(TAU, color=INK_2, lw=0.8, ls=":")
    b.axhline(0, color=INK_2, lw=0.6)
    b.plot(r["x"], r["d_true"], color=INK_2, lw=2, ls="--", label="true")
    b.plot(r["bx"], r["bd"], color=ORANGE, lw=1.2, marker="o", ms=3, label=METHOD_LABELS["baseline"])
    b.plot(r["x"], r["d_lsq"], color=YELLOW, lw=2, ls=(0, (4, 2)), label=f"parametric LSQ (K = {int(r['K_lsq'])})")
    other = 3 - int(r["K_pinn"])
    b.plot(r["x"], r[f"d_pinn_K{other}"], color=BLUE, lw=1, alpha=0.45, label=f"parametric PINN, K = {other} (rejected)")
    b.plot(r["x"], r["d_pinn"], color=BLUE, lw=2.2, label=f"parametric PINN, K = {int(r['K_pinn'])} (BIC)")
    _ylim(b, [r["d_true"], r["d_pinn"], r["d_lsq"], r[f"d_pinn_K{other}"]])
    b.set_xlim(0, 1)
    b.set_xlabel("x / L")
    b.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")

    _style(c, f"Weighted loss terms (K = {int(r['K_pinn'])})")
    for k, v in hist.terms.items():
        if k == "reg":
            continue  # switched off in this step
        c.semilogy(hist.step, v, color=TERM_COLORS[k], lw=2, label=k)
    for s in hist.stage_starts.values():
        c.axvline(s, color=INK_2, lw=0.8, ls=":")
    c.set_xlabel("iteration")
    c.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=3, loc="upper right")

    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_grid(fields: dict, h1: dict, cases, noises, seeds, out: Path) -> None:
    """Rows = cases, columns = noise. Parametric PINN: one thin line per seed.
    H1 PINN, baseline and LSQ: seed 0 only (Step 2 has only seed 0)."""
    fig, axes = plt.subplots(len(cases), len(noises), figsize=(4.4 * len(noises), 2.6 * len(cases)),
                             facecolor=SURFACE, squeeze=False, sharex=True)
    for i, case in enumerate(cases):
        for j, n in enumerate(noises):
            ax = axes[i, j]
            _style(ax, f"{case.name} · noise {n:.1%}" if n else f"{case.name} · noise 0%")
            ax.title.set_fontsize(10)
            runs = [fields.get((case.name, n, s)) for s in seeds]
            runs = [r for r in runs if r is not None]
            if not runs:
                ax.text(0.5, 0.5, "not run", ha="center", transform=ax.transAxes, color=INK_2)
                continue
            _support_zones(ax)
            ax.axhline(TAU, color=INK_2, lw=0.8, ls=":")
            ax.axhline(0, color=INK_2, lw=0.6)
            r0 = runs[0]
            ax.plot(r0["x"], r0["d_true"], color=INK_2, lw=2, ls="--", label="true")
            curves = [r0["d_true"]]
            hr = h1.get((case.name, n))
            if hr is not None:
                ax.plot(hr["x"], hr["d_pinn"], color=AQUA, lw=1.6, label="H1 PINN (Step 2, seed 0)")
                curves.append(hr["d_pinn"])
            ax.plot(r0["x"], r0["d_lsq"], color=YELLOW, lw=1.6, ls=(0, (4, 2)), label="parametric LSQ (seed 0)")
            for k, r in enumerate(runs):
                ax.plot(r["x"], r["d_pinn"], color=BLUE, lw=1.3, alpha=0.85,
                        label=f"parametric PINN ({len(runs)} seeds)" if k == 0 else None)
                curves.append(r["d_pinn"])
            _ylim(ax, curves)
            ax.set_xlim(0, 1)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="upper right")
            if i == len(cases) - 1:
                ax.set_xlabel("x / L")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def plot_errorbars(stats: list[dict], noises, out: Path) -> None:
    """Severity and FWHM as predicted / true, per damage and noise level.
    Markers = mean over the detected seeds, bars = min-max. H1 PINN: seed 0, no bar.
    stats rows: {label, noise, method, sev_ratio: [..], fwhm_ratio: [..]}"""
    methods = ["h1_pinn", "baseline", "param_lsq", "param_pinn"]
    labels = list(dict.fromkeys(s["label"] for s in stats))
    fig, axes = plt.subplots(2, len(noises), figsize=(5.2 * len(noises), 7.5), facecolor=SURFACE,
                             squeeze=False, sharey="row")
    for j, n in enumerate(noises):
        for row, key, ttl in ((0, "sev_ratio", "Severity, predicted / true"), (1, "fwhm_ratio", "FWHM, predicted / true")):
            ax = axes[row, j]
            _style(ax, f"{ttl} · noise {n:.1%}" if n else f"{ttl} · noise 0%")
            ax.title.set_fontsize(10)
            ax.axhline(1.0, color=INK_2, lw=1, ls="--")
            for mi, m in enumerate(methods):
                off = (mi - 1.5) * 0.17
                for li, lab in enumerate(labels):
                    rec = next((s for s in stats if s["label"] == lab and s["noise"] == n and s["method"] == m), None)
                    if rec is None or not rec[key]:
                        continue
                    v = np.array(rec[key], float)
                    mean = v.mean()
                    lo, hi = max(mean - v.min(), 0.0), max(v.max() - mean, 0.0)  # round-off can give -1e-17
                    ax.errorbar([li + off], [mean], yerr=[[lo], [hi]],
                                fmt="o", ms=8, color=METHOD_COLORS[m], mec=SURFACE, mew=1.5,
                                elinewidth=2, capsize=0)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_yticks([0.25, 0.5, 1, 2, 4] if key == "sev_ratio" else [0.25, 0.5, 1, 2, 4, 8])
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=METHOD_COLORS[m], mec=SURFACE, mew=1.5)
               for m in methods]
    fig.legend(handles, [METHOD_LABELS[m] for m in methods], loc="lower center", ncol=4, frameon=False,
               fontsize=9.5, labelcolor=INK)
    fig.suptitle("Dot = mean over detected seeds, bar = min–max. Missing dot = not detected in any seed. "
                 "H1 PINN: Step 2, seed 0 only.", x=0.01, ha="left", color=INK_2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)
