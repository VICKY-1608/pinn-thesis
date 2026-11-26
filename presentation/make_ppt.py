r"""Build results_presentation.pptx from the raw run files of Steps 1-3.

    .\.venv\Scripts\python presentation\make_ppt.py            # figures + deck + number check
    .\.venv\Scripts\python presentation\make_ppt.py --render   # also LibreOffice -> PDF -> PNG per slide

Rerun whenever results change. Nothing is typed in by hand:
  * every number on a slide or in the speaker notes goes through NUM(), which records
    the value, the file it came from and what it is (-> number_sources.md);
  * after the deck is written, every slide and every note is scanned for digits; any digit
    that is not part of a recorded number or of an explicitly listed structural label
    (slide numbers, "Step 1", "K = 2", registration number, date) fails the build;
  * every file-sourced number is then re-read from its file and compared.
Displayed values are rounded to the precision shown; number_sources.md lists the full value.

Inputs (read only):
  outputs/step1_experiments/<6 runs>/{metrics.json, model.pt, train.log}
  PINNs 2ND CASE/outputs/runs/<case>_noise<n>pct/{metrics.json, fields.npz}
  PINNs 3RD CASE/outputs/runs/<case>_noise<n>pct_seed<s>/{metrics.json, fields.npz, fit_K*.json, fit_K*.npz}
  PINNs 3RD CASE/outputs/h1_reference/runs/step30_noise<n>pct/{metrics.json, fields.npz}
Outputs (this folder): results_presentation.pptx, figures/*.png (300 dpi), number_sources.md,
  render/slide_XX.png (with --render).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S1 = ROOT / "outputs" / "step1_experiments"
S2 = ROOT / "PINNs 2ND CASE" / "outputs" / "runs"
S3 = ROOT / "PINNs 3RD CASE" / "outputs" / "runs"
S3H1 = ROOT / "PINNs 3RD CASE" / "outputs" / "h1_reference" / "runs"
FIG = HERE / "figures"
for p in (ROOT, ROOT / "PINNs 2ND CASE", ROOT / "PINNs 3RD CASE"):
    sys.path.insert(0, str(p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sympy as sp  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

import beam_pinn  # noqa: E402,F401  (sets float64)
from beam_pinn.analytical import E_EXPR, E_true, M_true, W_EXPR, w_true  # noqa: E402
from beam_pinn.data import make_measurements  # noqa: E402
from beam_pinn.model import BeamPINN  # noqa: E402
from beam_damage.cases import Q0, SIGMA_D  # noqa: E402
from beam_damage.data import SIGMA_FLOOR_REL  # noqa: E402
from beam_damage.metrics import MATCH_TOL, SUPPORT_ZONE, TAU  # noqa: E402
from param_damage.cases import ALL_BY_NAME  # noqa: E402
from param_damage.model import S_MAX, SIG_MAX, SIG_MIN  # noqa: E402

# --------------------------------------------------------------------------------------
# Identity and fixed choices
# --------------------------------------------------------------------------------------
# Personal details (author, registration number, guides and their affiliations) are NOT kept
# in the repository. They are read from presentation/personal_info.local.json (git-ignored);
# copy personal_info.example.json to that name and fill it in. Without it the deck is built
# with the placeholder values from the example file.
_INFO_FILE = HERE / "personal_info.local.json"
if not _INFO_FILE.exists():
    print(f"note: {_INFO_FILE.name} not found, using placeholders from personal_info.example.json", file=sys.stderr)
    _INFO_FILE = HERE / "personal_info.example.json"
_INFO = json.loads(_INFO_FILE.read_text(encoding="utf-8"))
AUTHOR = _INFO["author"]
REG_NO = _INFO["registration_number"]
INTERNAL_GUIDE = _INFO["internal_guide"]
EXTERNAL_GUIDE = _INFO["external_guide"]
DATE = dt.date.today().strftime("%d %B %Y")  # build date; change here if needed
TITLE = "Physics-Informed Neural Networks for Inverse Identification of Stiffness and Damage"
SUBTITLE = "Results on a 1-D Euler–Bernoulli beam with stiffness E(x)"
SHORT = f"PINN inverse identification · {AUTHOR}"

S1_RUNS = ["noise_0.0001_reg_1e-2", "noise_0.003_reg_1e-2", "noise_0.01_reg_1e-2",
           "noise_0.01_reg_1e-3", "noise_0.01_reg_3e-2", "noise_0.01_reg_1e-1"]
NOISES = [0.0, 0.003, 0.01]
SEEDS = [0, 1, 2]
CASES2 = ["healthy", "mid10", "mid30", "mid50", "support30", "two"]
CASES3 = CASES2 + ["step30"]

# colour-blind-safe (Okabe-Ito subset, checked under protan/deutan/tritan: min dE 8.6)
ACCENT = "#0072B2"
C_PARAM, C_H1, C_BASE, C_LSQ, C_TRUE, C_EXTRA = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#222222", "#CC79A7"
INK, INK2, GRID, MUTED = "#1a1a1a", "#555555", "#e3e3e3", "#9a9a9a"
BLUES = ["#08306b", "#2171b5", "#6baed6"]  # sequential, dark = least noise
METHOD = {
    "h1": dict(c=C_H1, label="Step 2 PINN (H1 prior)", m="D", ls="-"),
    "base": dict(c=C_BASE, label="Baseline: FD curvature", m="s", ls="-"),
    "lsq": dict(c=C_LSQ, label="Parametric LSQ (no network)", m="^", ls=(0, (3, 1.2, 1, 1.2))),
    "param": dict(c=C_PARAM, label="Parametric PINN (Step 3)", m="o", ls="-"),
}


# --------------------------------------------------------------------------------------
# Number registry
# --------------------------------------------------------------------------------------
class Registry:
    def __init__(self):
        self.rows: list[dict] = []

    def __call__(self, value, fmt, source: str, what: str, key=None) -> str:
        value = int(value) if isinstance(value, (int, np.integer)) else float(value)
        text = fmt(value) if callable(fmt) else format(value, fmt)
        self.rows.append(dict(text=text, value=value, source=source, what=what, key=key))
        return text


NUM = Registry()


def pct(nd):
    return lambda v: f"{100 * v:.{nd}f} %"


def g3(v):
    return f"{v:.3g}"


def gfull(v):  # plain number, e.g. 1000 instead of 1e+03
    return f"{v:g}"


def nz(v):  # noise level as given in the run arguments, e.g. 0.01 % / 0.3 % / 1 %
    return f"{100 * v:g} %"


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


_JCACHE: dict = {}


def jload(p: Path):
    if p not in _JCACHE:
        _JCACHE[p] = json.loads(p.read_text(encoding="utf-8"))
    return _JCACHE[p]


def jget(p: Path, key):
    v = jload(p)
    for k in key:
        v = v[k]
    return v


def JNUM(p: Path, key, fmt, what, scale=1.0):
    """Number read from a JSON file by key path; recorded for re-checking."""
    v = jget(p, key)
    v = int(v) if fmt == "d" else float(v) * scale
    return NUM(v, fmt, rel(p) + " :: " + ".".join(map(str, key)), what, key=(p, tuple(key), scale))


def nstr(n):
    return f"{100 * n:g}"


def noise_label(n):
    return "0 %" if n == 0 else f"{100 * n:g} %"


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
LOG_RE = re.compile(r"\[(\w+)\s*\] step\s+(\d+)\s+total=(\S+)\s+data=(\S+)\s+pde=(\S+)\s+bc=(\S+)\s+reg=(\S+)"
                    r"\s+\|E err\|=([\d.]+)%\s+\((\d+)s\)")


def parse_log(p: Path) -> dict:
    out = {k: [] for k in ("stage", "step", "total", "data", "pde", "bc", "reg", "eerr", "t")}
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        m = LOG_RE.search(line)
        if m:
            st, step, *vals = m.groups()
            out["stage"].append(st)
            out["step"].append(int(step))
            for k, v in zip(("total", "data", "pde", "bc", "reg", "eerr", "t"), vals):
                out[k].append(float(v))
    for k in out:
        if k != "stage":
            out[k] = np.array(out[k])
    return out


def load_step1() -> dict:
    xs = torch.linspace(0, 1, 501).unsqueeze(1)
    runs = {}
    for name in S1_RUNS:
        d = S1 / name
        m = jload(d / "metrics.json")
        a = m["args"]
        model = BeamPINN()
        model.load_state_dict(torch.load(d / "model.pt"))
        with torch.no_grad():
            E, w = model.E(xs), model.w(xs)
        Et, wt = E_true(xs), w_true(xs)
        e_rel = ((E - Et).norm() / Et.norm()).item()
        if abs(e_rel - m["metrics"]["E_rel_l2"]) > 1e-9:
            raise RuntimeError(f"{name}: model.pt does not reproduce metrics.json ({e_rel} vs {m['metrics']['E_rel_l2']})")
        meas = make_measurements(int(a["sensors"]), float(a["noise"]), int(a["seed"]))
        M = M_true(xs).squeeze().numpy()
        runs[name] = dict(dir=d, m=m, noise=float(a["noise"]), reg=float(a["w_reg"]), x=xs.squeeze().numpy(),
                          E=E.squeeze().numpy(), w=w.squeeze().numpy(), Et=Et.squeeze().numpy(),
                          wt=wt.squeeze().numpy(), weak=np.abs(M) < 0.1 * np.abs(M).max(),
                          sx=meas.x.squeeze().numpy(), sw=meas.w_obs.squeeze().numpy(), log=parse_log(d / "train.log"))
    return runs


def s2_dir(case, n):
    return S2 / f"{case}_noise{nstr(n)}pct"


def s3_dir(case, n, s):
    return S3 / f"{case}_noise{nstr(n)}pct_seed{s}"


def h1_dir(case, n):
    return S3H1 / f"{case}_noise{nstr(n)}pct" if case == "step30" else s2_dir(case, n)


def npz(p: Path):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def exact_w(x, E):
    """w'' = M/E, w(0) = w(1) = 0, M = q0 x(x-1)/2 (statically determinate), trapezoidal double integral."""
    k = Q0 * x * (x - 1.0) / 2.0 / E
    h = np.diff(x)
    slope = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) * h / 2)])
    w0 = np.concatenate([[0.0], np.cumsum((slope[1:] + slope[:-1]) * h / 2)])
    return w0 - w0[-1] * x


# --------------------------------------------------------------------------------------
# Figure helpers
# --------------------------------------------------------------------------------------
def setup_mpl():
    fams = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Calibri" if "Calibri" in fams else "DejaVu Sans",
        "mathtext.fontset": "stix", "font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 300, "lines.linewidth": 2.0, "axes.titlelocation": "left",
    })


def save(fig, name) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return p


def support_bands(ax, zone=SUPPORT_ZONE):
    for a, b in ((0, zone), (1 - zone, 1)):
        ax.axvspan(a, b, color="#f1f1f1", lw=0, zorder=0)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_schematic(n_sensors, sx) -> Path:
    fig, ax = plt.subplots(figsize=(12.3, 2.45))
    ax.set_axis_off()
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.62, 0.62)
    ax.add_patch(Rectangle((0, -0.05), 1, 0.1, color="#cfd8e3", zorder=2))
    ax.add_patch(Rectangle((0.44, -0.05), 0.12, 0.1, color=C_EXTRA, alpha=0.8, zorder=3, lw=0))
    ax.text(0.5, -0.13, "local damage: E drops", ha="center", va="top", color=INK, fontsize=12)
    for x0 in (0.0, 1.0):
        ax.add_patch(Polygon([[x0, -0.05], [x0 - 0.025, -0.17], [x0 + 0.025, -0.17]], color=INK2, zorder=2))
    ax.plot([0.975, 1.025], [-0.2, -0.2], color=INK2, lw=2)
    for xa in np.linspace(0.02, 0.98, 17):
        ax.add_patch(FancyArrowPatch((xa, 0.34), (xa, 0.07), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1.1))
    ax.plot([0.02, 0.98], [0.34, 0.34], color=INK2, lw=1.1)
    ax.text(0.5, 0.40, "known load q(x)", ha="center", va="bottom", color=INK, fontsize=12.5)
    ax.plot(sx, np.full_like(sx, -0.36), "o", color=ACCENT, ms=5.5, mec="white", mew=0.8)
    ax.text(0.5, -0.45, f"{n_sensors} deflection sensors w(xᵢ) with noise", ha="center", va="top", color=INK,
            fontsize=12.5)
    ax.text(0.2, -0.13, "unknown stiffness E(x)", ha="center", va="top", color=INK, fontsize=12)
    return save(fig, "s02_schematic")


def fig_equations() -> Path:
    lw = sp.latex(W_EXPR)
    le = sp.latex(E_EXPR)
    q0 = Fraction(Q0).limit_denominator(1000)
    rows = [
        ("Beam (all steps)", r"$\frac{d^2}{dx^2}\left[E(x)\,I\,\frac{d^2w}{dx^2}\right]=q(x),\qquad x\in[0,1]$"),
        ("Simply supported", r"$w(0)=w(1)=0,\qquad M=E\,I\,w^{\prime\prime}=0\ \ \mathrm{at}\ x=0,\,1$"),
        ("Step 1: smooth E", rf"$w(x)={lw},\qquad E(x)={le},\qquad q=(E\,I\,w^{{\prime\prime}})^{{\prime\prime}}$"),
        ("Step 2: damage", rf"$q=q_0={q0.numerator}/{q0.denominator}\ \Rightarrow\ M=q_0\,x(x-1)/2,\qquad"
                           rf"E=E_0\,[1-d(x)],\quad d=\sum_k s_k\,e^{{-(x-c_k)^2/2\sigma^2}},\ \sigma={SIGMA_D:g}$"),
        ("Step 3: parametric", r"$E(x)=E_0\prod_{k=1}^{K}\left[1-s_k\,e^{-(x-c_k)^2/2\sigma_k^2}\right],\qquad"
                               rf"s_k<{S_MAX:g},\ \ \sigma_k\in[{SIG_MIN:g},\,{SIG_MAX:g}]$"),
        ("", r"$K\in\{1,2\}\ \mathrm{chosen\ by}\ \ \mathrm{BIC}=\chi^2+(3K+1)\ln N_s$"),
    ]
    fig = plt.figure(figsize=(12.3, 4.5))
    for i, (lab, eq) in enumerate(rows):
        y = 1 - (i + 0.5) / len(rows)
        fig.text(0.005, y, lab, ha="left", va="center", fontsize=15, color=ACCENT, weight="bold")
        fig.text(0.19, y, eq, ha="left", va="center", fontsize=19, color=INK)
    for i in (1, 2, 3, 4):
        fig.add_artist(Line2D([0.005, 0.995], [1 - i / len(rows)] * 2, color=GRID, lw=1))
    return save(fig, "s03_equations")


def fig_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)

    def box(x, y, w, h, text, fc="#eef4fa", ec=ACCENT, fs=12.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.18", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=INK2, lw=1.3))

    box(0.1, 2.75, 1.1, 1.0, "x")
    box(2.0, 4.3, 3.0, 1.4, "w-network\ntanh MLP")
    box(2.0, 1.0, 3.0, 1.5, "E-network: exp(MLP)\nStep 3: E(E₀, c, s, σ)")
    arrow((1.2, 3.5), (2.0, 4.9))
    arrow((1.2, 3.0), (2.0, 1.75))
    box(5.8, 2.6, 2.0, 1.3, "autograd\nw″,  M = EIw″\nM″", fc="#f6f6f6", ec=INK2, fs=11.5)
    arrow((5.0, 4.9), (6.5, 3.95))
    arrow((5.0, 1.75), (6.5, 2.55))
    box(8.3, 4.6, 1.6, 0.85, "data", fc="white", ec=C_PARAM, fs=11.5)
    box(8.3, 3.3, 1.6, 0.85, "PDE", fc="white", ec=C_PARAM, fs=11.5)
    box(8.3, 2.0, 1.6, 0.85, "BC", fc="white", ec=C_PARAM, fs=11.5)
    box(8.3, 0.7, 1.6, 0.85, "prior on E", fc="white", ec=C_PARAM, fs=11)
    arrow((5.0, 5.2), (8.3, 5.0))
    arrow((7.8, 3.4), (8.3, 3.7))
    arrow((7.8, 3.0), (8.3, 2.45))
    arrow((5.0, 1.3), (8.3, 1.1))
    ax.text(9.1, 6.15, "loss terms", ha="center", va="center", fontsize=11.5, color=INK2)
    ax.text(3.5, 0.35, "Adam → L-BFGS update both networks", ha="center", va="center", fontsize=11.5, color=INK2)
    return save(fig, "s04_architecture")


def fig_loss_eq() -> Path:
    rows = [
        r"$\mathcal{L}=\lambda_{data}\,\mathcal{L}_{data}+\lambda_{PDE}\,\mathcal{L}_{PDE}+\lambda_{BC}\,\mathcal{L}_{BC}"
        r"+\lambda_{reg}\,\mathcal{L}_{reg}$",
        r"$\mathcal{L}_{data}=\frac{1}{N_s}\sum_i\left(\frac{w_\theta(x_i)-\hat w_i}{\sigma}\right)^2$",
        r"$\mathcal{L}_{PDE}=\frac{1}{N_c}\sum_j\left(\frac{(E\,I\,w_\theta^{\prime\prime})^{\prime\prime}-q}{q_{rms}}\right)^2$",
        r"$\mathcal{L}_{BC}=\overline{\left(\frac{w(0,1)}{w_{max}}\right)^2}+\overline{\left(\frac{M(0,1)}{M_{ref}}\right)^2}$",
        r"$\mathcal{L}_{reg}=\overline{E^{\prime}(x)^2}$",
    ]
    fig = plt.figure(figsize=(6.0, 3.9))
    for i, eq in enumerate(rows):
        fig.text(0.01, 1 - (i + 0.5) / len(rows), eq, ha="left", va="center", fontsize=19 if i == 0 else 20, color=INK)
    return save(fig, "s04_loss_equation")


def fig_s1_deflection(r1) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 4.25), gridspec_kw=dict(width_ratios=[1.15, 1]))
    r = r1["noise_0.01_reg_1e-2"]
    a.plot(r["x"], r["wt"], color=C_TRUE, ls=(0, (5, 2)), lw=2.4, label="exact (manufactured) solution")
    a.plot(r["x"], r["w"], color=C_PARAM, lw=2, label="PINN w(x)")
    a.plot(r["sx"], r["sw"], "o", color=MUTED, ms=5.5, mec="white", mew=0.8, label="40 noisy sensors (1 % noise)")
    a.set_title("Deflection at 1 % noise")
    a.set_xlabel("x / L (–)")
    a.set_ylabel("w (–, nondimensional)")
    a.legend(frameon=False, loc="lower center")
    for name, c, ls in zip(S1_RUNS[:3], BLUES, ["-", "--", ":"]):
        rr = r1[name]
        b.plot(rr["x"], 1e3 * (rr["w"] - rr["wt"]), color=c, ls=ls, lw=2, label=f"noise {100 * rr['noise']:g} %")
    b.axhline(0, color=INK2, lw=0.8)
    b.set_title("PINN − exact", pad=26)
    b.set_xlabel("x / L (–)")
    b.set_ylabel(r"$(w_{PINN}-w_{exact})\times 10^{3}$ (–)")
    b.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=11)
    fig.tight_layout()
    return save(fig, "s06_step1_deflection")


def fig_s1_E(r1) -> Path:
    fig, a = plt.subplots(figsize=(7.7, 4.35))
    r0 = r1[S1_RUNS[0]]
    a.fill_between(r0["x"], 0, 1, where=r0["weak"], transform=a.get_xaxis_transform(), color="#efefef", lw=0,
                   label="|M| < 10 % of max (E weakly identifiable)")
    a.plot(r0["x"], r0["Et"], color=C_TRUE, ls=(0, (5, 2)), lw=2.6, label="true E(x)")
    for name, c, ls in zip(S1_RUNS[:3], BLUES, ["-", "--", ":"]):
        rr = r1[name]
        a.plot(rr["x"], rr["E"], color=c, ls=ls, lw=2.1, label=f"PINN, noise {100 * rr['noise']:g} %")
    a.set_xlabel("x / L (–)")
    a.set_ylabel("E / E₀ (–)")
    a.set_xlim(0, 1)
    a.legend(frameon=False, fontsize=10.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    return save(fig, "s07_step1_E")


def fig_s1_loss(r1) -> Path:
    lg = r1["noise_0.01_reg_1e-2"]["log"]
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 4.4), sharex=True)
    titles = {"data": "Data term  λ_data·L_data", "pde": "PDE term  λ_PDE·L_PDE",
              "bc": "BC term  λ_BC·L_BC", "reg": "Smoothness prior  λ_reg·L_reg"}
    starts = {}
    for st, s in zip(lg["stage"], lg["step"]):
        starts.setdefault(st, s)
    for ax, k in zip(axes.ravel(), ("data", "pde", "bc", "reg")):
        ax.semilogy(lg["step"], lg[k], color=ACCENT, lw=2, marker="o", ms=3)
        ax.set_title(titles[k], fontsize=12.5)
        for st, s in starts.items():
            if s > 0:
                ax.axvline(s, color=INK2, lw=0.9, ls=":")
        ax.set_ylabel("weighted value (–)", fontsize=11.5)
    ymax = axes[0, 0].get_ylim()[1]
    starts = {k: v for k, v in starts.items() if k in ("warmup", "adam", "lbfgs")}
    for st, s in starts.items():
        axes[0, 0].text(s + 60, ymax * 0.6, {"warmup": "warm-up", "adam": "Adam", "lbfgs": "L-BFGS"}[st],
                        fontsize=10.5, color=INK2, va="top")
    for ax in axes[1]:
        ax.set_xlabel("optimiser step")
    fig.tight_layout()
    return save(fig, "s08_step1_loss")


def fig_s1_reg(r1) -> Path:
    names = ["noise_0.01_reg_1e-3", "noise_0.01_reg_1e-2", "noise_0.01_reg_3e-2", "noise_0.01_reg_1e-1"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 4.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
    r0 = r1[names[0]]
    a.plot(r0["x"], r0["Et"], color=C_TRUE, ls=(0, (5, 2)), lw=2.6, label="true E(x)")
    cols = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    lss = [":", "-", "--", "-."]
    for nm, c, ls in zip(names, cols, lss):
        a.plot(r1[nm]["x"], r1[nm]["E"], color=c, ls=ls, lw=2, label=f"λ_reg = {r1[nm]['reg']:g}")
    a.set_xlabel("x / L (–)")
    a.set_ylabel("E / E₀ (–)")
    a.legend(frameon=False, fontsize=10.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    regs = [r1[nm]["reg"] for nm in names]
    whole = [100 * r1[nm]["m"]["metrics"]["E_rel_l2"] for nm in names]
    inner = [100 * r1[nm]["m"]["metrics"]["E_rel_l2_identifiable_region"] for nm in names]
    b.semilogx(regs, whole, "o-", color=ACCENT, ms=8, mec="white", mew=1.5, label="whole beam")
    b.semilogx(regs, inner, "s--", color=C_EXTRA, ms=8, mec="white", mew=1.5, label="interior (|M| ≥ 10 % max)")
    b.set_title("E error vs smoothness weight")
    b.set_xlabel("λ_reg (–)")
    b.set_ylabel("relative L2 error of E (%)")
    b.set_ylim(0, max(whole) * 1.2)
    b.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return save(fig, "s09_step1_reg")


def fig_cases() -> Path:
    x = np.linspace(0, 1, 2001)
    fig, axes = plt.subplots(1, 7, figsize=(12.3, 2.15), sharey=True)
    for ax, c in zip(axes, CASES3):
        support_bands(ax)
        ax.plot(x, ALL_BY_NAME[c].d(x), color=C_TRUE, lw=2)
        ax.set_title(c + (" (Step 3)" if c == "step30" else ""), fontsize=11.5, loc="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 0.55)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("x / L (–)", fontsize=11)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("true d(x) (–)", fontsize=11)
    fig.tight_layout(w_pad=0.6)
    return save(fig, "s10_cases")


def _clip_markers(ax, x, y, lo, hi, color):
    up, dn = y > hi, y < lo
    if up.any():
        ax.plot(x[up], np.full(up.sum(), hi), "^", color=color, ms=6, clip_on=False)
    if dn.any():
        ax.plot(x[dn], np.full(dn.sum(), lo), "v", color=color, ms=6, clip_on=False)


def fig_s2_grid() -> Path:
    cases = ["mid30", "two", "support30"]
    lo, hi = -0.25, 0.6
    fig, axes = plt.subplots(3, 3, figsize=(12.3, 4.6), sharex=True, sharey=True)
    for i, c in enumerate(cases):
        for j, n in enumerate(NOISES):
            ax = axes[i, j]
            f = npz(s2_dir(c, n) / "fields.npz")
            support_bands(ax)
            ax.axhline(TAU, color=INK2, lw=0.8, ls=":")
            ax.plot(f["x"], f["d_true"], color=C_TRUE, ls=(0, (5, 2)), lw=2.2)
            ax.plot(f["bx"], np.clip(f["bd"], lo, hi), color=C_BASE, lw=1.1, marker="s", ms=2.8)
            _clip_markers(ax, f["bx"], f["bd"], lo, hi, C_BASE)
            ax.plot(f["x"], f["d_pinn"], color=C_H1, lw=2.2)
            ax.set_ylim(lo, hi)
            ax.set_xlim(0, 1)
            if i == 0:
                ax.set_title(f"noise {noise_label(n)}", loc="center", fontsize=12.5)
            if j == 0:
                ax.set_ylabel(f"{c}\nd(x) (–)", fontsize=11.5)
            if i == 2:
                ax.set_xlabel("x / L (–)", fontsize=11.5)
            ax.tick_params(labelsize=10)
    handles = [Line2D([], [], color=C_TRUE, ls=(0, (5, 2)), lw=2.2, label="true d(x)"),
               Line2D([], [], color=C_H1, lw=2.2, label="Step 2 PINN"),
               Line2D([], [], color=C_BASE, lw=1.1, marker="s", ms=4, label="baseline (triangles: off scale)"),
               Line2D([], [], color=INK2, lw=0.8, ls=":", label="5 % detection threshold")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4)
    return save(fig, "s11_step2_profiles")


def fig_s3_grid() -> Path:
    cases = ["mid30", "two", "step30"]
    lo, hi = -0.12, 0.6
    fig, axes = plt.subplots(3, 3, figsize=(12.3, 4.6), sharex=True, sharey=True)
    for i, c in enumerate(cases):
        for j, n in enumerate(NOISES):
            ax = axes[i, j]
            support_bands(ax)
            ax.axhline(TAU, color=INK2, lw=0.8, ls=":")
            f0 = npz(s3_dir(c, n, 0) / "fields.npz")
            ax.plot(f0["x"], f0["d_true"], color=C_TRUE, ls=(0, (5, 2)), lw=2.2, zorder=5)
            h = npz(h1_dir(c, n) / "fields.npz")
            ax.plot(h["x"], h["d_pinn"], color=C_H1, lw=1.8)
            for s in SEEDS:
                f = npz(s3_dir(c, n, s) / "fields.npz")
                ax.plot(f["x"], f["d_lsq"], color=C_LSQ, lw=1.5, ls=METHOD["lsq"]["ls"])
                ax.plot(f["x"], f["d_pinn"], color=C_PARAM, lw=1.6)
            ax.set_ylim(lo, hi)
            ax.set_xlim(0, 1)
            if i == 0:
                ax.set_title(f"noise {noise_label(n)}", loc="center", fontsize=12.5)
            if j == 0:
                ax.set_ylabel(f"{c}\nd(x) (–)", fontsize=11.5)
            if i == 2:
                ax.set_xlabel("x / L (–)", fontsize=11.5)
            ax.tick_params(labelsize=10)
    handles = [Line2D([], [], color=C_TRUE, ls=(0, (5, 2)), lw=2.2, label="true d(x)"),
               Line2D([], [], color=C_PARAM, lw=1.8, label="parametric PINN (3 seeds)"),
               Line2D([], [], color=C_LSQ, lw=1.6, ls=METHOD["lsq"]["ls"], label="parametric LSQ (3 seeds; peaks > 0.6 cut)"),
               Line2D([], [], color=C_H1, lw=1.8, label="Step 2 PINN (seed 0)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4)
    return save(fig, "s12_step3_profiles")


def ratio_records():
    """(case, noise, method) -> list of (sev_ratio, fwhm_ratio) over detected seeds, plus n_detected / n_runs."""
    out = {}
    for c in ["mid30", "mid50", "step30"]:
        for n in NOISES:
            m = jload(h1_dir(c, n) / "metrics.json")["pinn"]["spots"][0]
            out[(c, n, "h1")] = ([(m["sev_pred"] / m["severity"], m["fwhm_pred"] / m["fwhm"])] if m["detected"] else [], 1)
            for key, mk in (("base", "baseline"), ("lsq", "param_lsq"), ("param", "param_pinn")):
                vals = []
                for s in SEEDS:
                    sp_ = jload(s3_dir(c, n, s) / "metrics.json")[mk]["spots"][0]
                    if sp_["detected"]:
                        vals.append((sp_["sev_pred"] / sp_["severity"], sp_["fwhm_pred"] / sp_["fwhm"]))
                out[(c, n, key)] = (vals, len(SEEDS))
    return out


def fig_s3_ratios(rr) -> Path:
    cases = ["mid30", "mid50", "step30"]
    meths = ["h1", "base", "lsq", "param"]
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 4.55), sharey="row", sharex=True)
    for j, c in enumerate(cases):
        for row in (0, 1):
            ax = axes[row, j]
            ax.axhline(1, color=C_TRUE, lw=1.2, ls=(0, (5, 2)))
            for mi, mk in enumerate(meths):
                for ni, n in enumerate(NOISES):
                    vals, nrun = rr[(c, n, mk)]
                    xpos = ni + (mi - 1.5) * 0.17
                    if not vals:
                        ax.text(xpos, 0.16, "×", color=METHOD[mk]["c"], ha="center", va="center", fontsize=12)
                        continue
                    v = np.array([t[row] for t in vals])
                    mean = v.mean()
                    ax.errorbar([xpos], [mean], yerr=[[max(mean - v.min(), 0)], [max(v.max() - mean, 0)]],
                                fmt=METHOD[mk]["m"], ms=7, color=METHOD[mk]["c"], mec="white", mew=1.2, elinewidth=2,
                                capsize=0)
                    if len(vals) < nrun:
                        ax.text(xpos, mean * 1.28, f"{len(vals)}/{nrun}", color=INK2, ha="center", fontsize=9)
            ax.set_yscale("log")
            ax.set_ylim(0.14, 7.5) if row == 1 else ax.set_ylim(0.14, 3.2)
            ticks = [0.25, 0.5, 1, 2, 4] if row == 1 else [0.25, 0.5, 1, 2]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(range(len(NOISES)))
            ax.set_xticklabels([noise_label(n) for n in NOISES])
            if row == 0:
                ax.set_title(c, loc="center", fontsize=12.5)
            if row == 1:
                ax.set_xlabel("noise level")
        axes[0, 0].set_ylabel("severity\npredicted / true (–)", fontsize=11.5)
        axes[1, 0].set_ylabel("width (FWHM)\npredicted / true (–)", fontsize=11.5)
    handles = [Line2D([], [], marker=METHOD[m]["m"], ls="", ms=8, color=METHOD[m]["c"], mec="white", label=METHOD[m]["label"])
               for m in meths]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.5)
    return save(fig, "s13_step3_ratios")


def false_alarm_table():
    """method -> noise -> (n_false_total, n_runs, worst background |d|)."""
    out = {m: {} for m in ("h1", "base", "lsq", "param")}
    for n in NOISES:
        tot, worst = 0, 0.0
        for c in CASES3:
            mm = jload(h1_dir(c, n) / "metrics.json")["pinn"]
            tot += mm["n_false"]
            worst = max(worst, mm["background_max_abs"])
        out["h1"][n] = (tot, len(CASES3), worst)
        for key, mk in (("base", "baseline"), ("lsq", "param_lsq"), ("param", "param_pinn")):
            tot, worst, cnt = 0, 0.0, 0
            for c in CASES3:
                for s in SEEDS:
                    mm = jload(s3_dir(c, n, s) / "metrics.json")[mk]
                    tot += mm["n_false"]
                    worst = max(worst, mm["background_max_abs"])
                    cnt += 1
            out[key][n] = (tot, cnt, worst)
    return out


def fig_false_alarms(fa) -> Path:
    meths = ["base", "h1", "lsq", "param"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 4.3))
    w = 0.2
    for mi, mk in enumerate(meths):
        xs = np.arange(len(NOISES)) + (mi - 1.5) * w
        rate = [fa[mk][n][0] / fa[mk][n][1] for n in NOISES]
        a.bar(xs, rate, width=w * 0.92, color=METHOD[mk]["c"], label=METHOD[mk]["label"])
        for x0, n, r in zip(xs, NOISES, rate):
            a.text(x0, r + 0.03, f"{fa[mk][n][0]}/{fa[mk][n][1]}", ha="center", va="bottom", fontsize=9, color=INK2,
                   rotation=90)
        worst = [fa[mk][n][2] for n in NOISES]
        b.bar(xs, worst, width=w * 0.92, color=METHOD[mk]["c"])
    a.set_xticks(range(len(NOISES)))
    a.set_xticklabels([noise_label(n) for n in NOISES])
    a.set_xlabel("noise level")
    a.set_ylabel("false alarms per run (–)")
    a.set_title("False alarms (label = alarms / runs)")
    a.set_ylim(0, max(fa["base"][n][0] / fa["base"][n][1] for n in NOISES) * 1.35)
    b.set_yscale("log")
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xticks(range(len(NOISES)))
    b.set_xticklabels([noise_label(n) for n in NOISES])
    b.set_xlabel("noise level")
    b.set_ylabel("worst |d̂| away from damage (–)")
    b.set_title("Largest artefact, worst run")
    a.legend(frameon=False, loc="upper left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "s14_false_alarms")


def chi2_records():
    """0 % noise: chi2 of the PINN's w network vs chi2 of the exact deflection of the PINN's E (BIC-chosen K)."""
    out = {}
    for c in ["mid30", "mid50", "step30", "two"]:
        for s in SEEDS:
            d = s3_dir(c, 0.0, s)
            m = jload(d / "metrics.json")
            K = int(m["param_pinn"]["K"])
            f = npz(d / "fields.npz")
            fit = npz(d / f"fit_K{K}.npz")
            sig = m["sigma_loss"]
            # sanity: the same integrator reproduces the stored true deflection
            w_chk = exact_w(f["x"], 1.0 - f["d_true"]) if c != "two" else None
            if w_chk is not None and np.abs(w_chk - f["w_true"]).max() > 1e-5:
                raise RuntimeError(f"exact_w check failed for {c}: {np.abs(w_chk - f['w_true']).max()}")
            w_ex = np.interp(f["sx"], f["x"], exact_w(f["x"], fit["E"]))
            out[(c, s)] = dict(K=K, net=m["param_pinn"]["fits"][str(K)]["chi2_sum"],
                               exact=float(np.sum(((w_ex - f["sw"]) / sig) ** 2)),
                               lsq=m["param_lsq"]["fits"][str(m["param_lsq"]["K"])]["chi2_sum"],
                               n=int(m["n_sensors"]), path=d)
    return out


def fig_chi2(cr) -> Path:
    """One vertical segment per run: from the network's chi2 (dot) to the exact-forward chi2 (diamond)."""
    cases = ["mid30", "mid50", "step30", "two"]
    fig, ax = plt.subplots(figsize=(12.3, 4.25))
    for ci, c in enumerate(cases):
        for si, s in enumerate(SEEDS):
            r = cr[(c, s)]
            x0 = ci + (si - 1) * 0.22
            ax.plot([x0, x0], [r["net"], r["exact"]], color=INK2, lw=1.6, zorder=2)
            ax.plot(x0, r["net"], "o", color=ACCENT, ms=10, mec="white", mew=1.2, zorder=3)
            ax.plot(x0, r["exact"], "D", color=C_EXTRA, ms=9, mec="white", mew=1.2, zorder=3)
            ax.text(x0 + 0.04, r["exact"] * 1.12, f"s{s}, K={r['K']}", fontsize=9.5, color=INK2, va="bottom")
    n = cr[("mid30", 0)]["n"]
    ax.axhline(n, color=INK2, lw=1.1, ls="--", zorder=1)
    ax.text(-0.47, n * 1.08, f"χ² = {n}: one σ per sensor", ha="left", va="bottom", fontsize=10.5, color=INK2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(cases)
    ax.set_xlim(-0.5, len(cases) - 0.5)
    ax.set_ylabel("χ² over 40 sensors (σ = 0.1 % floor)")
    ax.set_xlabel("case, 0 % noise; one line per seed (s0–s2), K chosen by BIC")
    handles = [Line2D([], [], marker="o", ls="", ms=10, color=ACCENT, mec="white", label="PINN's own w-network"),
               Line2D([], [], marker="D", ls="", ms=9, color=C_EXTRA, mec="white",
                      label="exact deflection of the E the PINN reports")]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=11.5, ncol=2)
    ax.set_ylim(4, max(cr[k]["exact"] for k in cr) * 6)
    fig.tight_layout()
    return save(fig, "s15_chi2")


# --------------------------------------------------------------------------------------
# Deck
# --------------------------------------------------------------------------------------
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

SW, SH = 13.333, 7.5
LM = 0.5  # left margin (in)
CW = SW - 2 * LM  # content width
TOP = 1.32  # content top
FOOT = 7.02


def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SW), Inches(SH)
        self.layout = self.prs.slide_layouts[6]
        self.slides = []

    # --- primitives ---
    def text(self, slide, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, name=None, bullets=False, space=6):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Inches(0.04))
        for i, para in enumerate([paras] if isinstance(paras, str) else paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space)
            if bullets:
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", str(Emu(Inches(0.32))))
                pPr.set("indent", str(-Emu(Inches(0.32))))
                bc = pPr.makeelement(qn("a:buClr"), {})
                bc.append(bc.makeelement(qn("a:srgbClr"), {"val": ACCENT.lstrip("#")}))
                pPr.append(bc)
                pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
                pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
            segs = para if isinstance(para, list) else [(para, bold)]
            for seg, b in segs:
                r = p.add_run()
                r.text = seg
                r.font.size, r.font.bold, r.font.name = Pt(size), b, "Calibri"
                r.font.color.rgb = rgb(color)
        return tb

    def picture(self, slide, path, x, y, w, h):
        from PIL import Image
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                        Inches(pw), Inches(ph))

    def rect(self, slide, x, y, w, h, color, name=None):
        s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(color)
        s.line.fill.background()
        if name:
            s.name = name
        return s

    # --- slide kinds ---
    def new(self, title, section, notes):
        s = self.prs.slides.add_slide(self.layout)
        self.text(s, LM, 0.32, CW, 0.75, title, size=28, bold=True, anchor=MSO_ANCHOR.BOTTOM, name="title")
        self.rect(s, LM, 1.12, 1.1, 0.06, ACCENT, name="accent")
        self.rect(s, LM, FOOT - 0.08, CW, 0.012, GRID, name="footer_rule")
        self.text(s, LM, FOOT, 8, 0.35, f"{section}   ·   {SHORT}", size=11, color=INK2, name="footer")
        s.notes_slide.notes_text_frame.text = notes
        self.slides.append(s)
        return s

    def takeaway(self, slide, lines, y=5.98, h=0.92):
        self.rect(slide, LM, y + 0.06, 0.06, h - 0.14, ACCENT)
        self.text(slide, LM + 0.18, y, CW - 0.2, h, lines, size=16, anchor=MSO_ANCHOR.MIDDLE, space=3)

    def table(self, slide, x, y, w, rows, col_w, size=14, row_h=0.42):
        gs = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
        tbl = gs.table
        tblPr = gs._element.graphic.graphicData.tbl.tblPr
        style = tblPr.find(qn("a:tableStyleId"))
        if style is not None:
            style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # "No Style, Table Grid"
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.text = ""
                p = cell.text_frame.paragraphs[0]
                r = p.add_run()
                r.text = val
                r.font.size, r.font.name, r.font.bold = Pt(size), "Calibri", i == 0
                r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(ACCENT if i == 0 else ("#f4f7fb" if i % 2 else "#ffffff"))
                cell.margin_left = cell.margin_right = Inches(0.06)
        return gs

    def finish(self, path):
        n = len(self.slides)
        for i, s in enumerate(self.slides, 1):
            if i == 1:
                continue
            self.text(s, SW - LM - 1.5, FOOT, 1.5, 0.35, f"{i} / {n}", size=11, color=INK2, align=PP_ALIGN.RIGHT,
                      name="slide_no")
        self.prs.save(path)


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------
def build(out_pptx: Path):
    setup_mpl()
    r1 = load_step1()
    d = Deck()
    m1 = {k: r1[k]["dir"] / "metrics.json" for k in r1}
    k1 = "noise_0.01_reg_1e-2"
    a1 = m1[k1]
    cfg3 = s3_dir("mid30", 0.0, 0) / "fit_K1.json"
    n_sens = int(jget(a1, ("args", "sensors")))

    # ---------------- 1. Title ----------------
    s = d.prs.slides.add_slide(d.layout)
    d.slides.append(s)
    d.rect(s, 0, 0, SW, 0.22, ACCENT)
    d.text(s, 0.9, 1.55, SW - 1.8, 1.6, TITLE, size=36, bold=True, anchor=MSO_ANCHOR.BOTTOM)
    d.text(s, 0.9, 3.2, SW - 1.8, 0.6, SUBTITLE, size=22, color=ACCENT)
    d.rect(s, 0.9, 4.0, 1.4, 0.06, ACCENT)
    d.text(s, 0.9, 4.3, SW - 1.8, 2.2, [
        [(AUTHOR, True), (f"   ·   Reg. no. {REG_NO}", False)],
        f"Internal guide: {INTERNAL_GUIDE}",
        f"External guide: {EXTERNAL_GUIDE}",
        f"M.Tech thesis review   ·   {DATE}",
    ], size=18, color=INK, space=8)
    s.notes_slide.notes_text_frame.text = (
        "Introduce yourself and the guides. One sentence on the topic: I use physics-informed neural networks to "
        "recover the stiffness of a beam, and local stiffness loss (damage), from a few noisy deflection "
        "measurements. All results in this talk are for a one-dimensional Euler–Bernoulli beam with synthetic "
        "data, in three steps: a smooth stiffness profile, free-form damage identification, and a parametric "
        "damage model. Composite structures are the target application and come back only in future work.")

    # ---------------- 2. Problem & objectives ----------------
    sx = make_measurements(n_sens, 0.0, 0).x.squeeze().numpy()
    p = fig_schematic(n_sens, sx)
    noise_s1 = sorted({r1[k]["noise"] for k in r1})
    s = d.new("Problem and objectives", "Introduction", (
        "Motivation: stiffness cannot be measured directly in a structure in service, but deflections can. Damage "
        "shows up as a local loss of bending stiffness E(x). Recovering E(x) from deflections is an inverse "
        "problem, and it is ill-posed: E enters the beam equation only through the curvature w'', so noise in "
        "the measured deflection is amplified twice by differentiation. Near the pinned supports the bending "
        "moment is zero, so E there has almost no effect on the deflection at all. "
        "Gap this work addresses: how well can a PINN, which combines the measurements with the governing "
        "equation instead of a finite-difference or finite-element model, recover a stiffness profile and the "
        "location, severity and width of damage from sparse noisy deflection data, and where does it fail? "
        f"Setup used throughout: {n_sens} deflection sensors, known load, simply supported beam, synthetic data "
        "with a known true answer, so every error can be measured exactly."))
    d.picture(s, p, LM, TOP, CW, 2.5)
    d.text(s, LM, 3.95, CW, 2.9, [
        f"Inverse problem: from the known load and {n_sens} noisy deflection readings, find the stiffness E(x)",
        "A local drop in E(x) is damage: an inspector needs its location, severity and width",
        "Objective 1 (Step 1): identify a smooth, graded E(x) with a PINN",
        "Objective 2 (Step 2): locate and size local damage; compare with the finite-difference curvature method",
        f"Objective 3 (Step 3): parametric damage model (location, severity, width, E₀), "
        f"{NUM(len(SEEDS), 'd', 'run_param_study.py seeds / outputs/runs/*_seed{0,1,2}', 'noise seeds per setting')} "
        "noise seeds per setting",
    ], size=18, bullets=True, space=5)

    # ---------------- 3. Physics ----------------
    p = fig_equations()
    s = d.new("Governing physics", "Method", (
        "Line 1 is the static Euler–Bernoulli beam equation: the second derivative of the bending moment "
        "M = E I w'' equals the distributed load q. Everything is nondimensional: x is position over length, E is "
        "stiffness over a reference value E0, w is scaled so that it is of order one. "
        "Line 2: simply supported (pinned) ends, no deflection and no moment at x = 0 and 1. "
        "Step 1 uses a manufactured solution: I chose the deflection and a graded stiffness with a bump and a dip, "
        "and computed the load that makes the equation exact, so the true E is known exactly. "
        "Steps 2 and 3 use the same uniform load for every case, as in a real test, so damage changes only the "
        "deflection. With a uniform load the beam is statically determinate: M(x) is known without knowing E. "
        "Damage is a Gaussian dip d(x) of severity s at centre c. "
        "Step 3 makes the damage itself the unknown: E0 plus centre, severity and width of each of K damages, "
        "with bounds enforced by reparametrisation. K = 1 and K = 2 are both fitted, and the Bayesian information "
        "criterion picks one: it rewards a better fit but charges for each extra parameter."))
    d.picture(s, p, LM, TOP + 0.05, CW, 4.6)
    d.text(s, LM, 6.05, CW, 0.8, "Constants and expressions are read from the project code (beam_pinn/analytical.py, "
           "beam_damage/cases.py, param_damage/model.py).", size=13, color=INK2)

    # ---------------- 4. Architecture & loss ----------------
    net = BeamPINN()
    wl = [m for m in net.w_net.net if isinstance(m, torch.nn.Linear)]
    el = [m for m in net.e_net.net if isinstance(m, torch.nn.Linear)]
    src_model = "beam_pinn/model.py (BeamPINN defaults)"
    W = lambda k: JNUM(a1, ("config", "weights", k), gfull, f"loss weight λ_{k}, Step 1-2")  # noqa: E731
    s = d.new("PINN architecture and loss", "Method", (
        "Two small fully connected networks take the position x. The w-network outputs the deflection; the "
        "E-network outputs the stiffness through an exponential, so E is always positive. In Step 3 the "
        "E-network is replaced by the parametric damage model. Automatic differentiation gives w'', the moment "
        "M = E I w'' and its second derivative, so the beam equation can be checked at any point without a mesh. "
        "Each loss term is divided by a physical scale so it is of order one: the data term by the noise level "
        "sigma, which makes it a chi-square per sensor (about 1 at a good fit, not 0); the PDE term by the RMS load; "
        "the boundary terms by the peak deflection and a reference moment. The weights are then tolerances: "
        "lambda = 1000 means the physics is trusted to about 3 % of the load. The smoothness prior on E is used in "
        "Steps 1 and 2 only; in Step 3 the parametric model itself is the prior, and the prior weight is 0. "
        "At 0 % noise the data term uses a floor sigma of 0.1 % of the maximum deflection."))
    d.picture(s, fig_architecture(), LM, TOP, 6.4, 4.3)
    d.picture(s, fig_loss_eq(), 7.05, TOP, 5.8, 3.0)
    reg3 = NUM(0.0, g3, "PINNs 3RD CASE/param_damage/trainer.py ParamConfig weights (reg=0.0)", "λ_reg in Step 3")
    d.text(s, 7.05, 4.4, 5.8, 2.5, [
        f"w-net: {NUM(len(wl) - 1, 'd', src_model, 'w-net hidden layers')} hidden layers × "
        f"{NUM(wl[0].out_features, 'd', src_model, 'w-net width')} tanh",
        f"E-net: {NUM(len(el) - 1, 'd', src_model, 'E-net hidden layers')} × "
        f"{NUM(el[0].out_features, 'd', src_model, 'E-net width')} tanh, E = exp(·) > 0",
        "Step 3: E-net replaced by E₀ and (c, s, σ) per damage",
        f"λ_data = {W('data')}, λ_PDE = {W('pde')}, λ_BC = {W('bc')}, λ_reg = {W('reg')} (Step 3: {reg3})",
        "Derivatives by automatic differentiation, float64",
    ], size=16, bullets=True, space=4)

    # ---------------- 5. Training setup ----------------
    t1 = [r1[k]["log"]["t"][-1] for k in S1_RUNS]
    t2 = [jload(s2_dir(c, n) / "metrics.json")["train_seconds"] for c in CASES2 for n in NOISES]
    t3 = [jload(s3_dir(c, n, sd) / "metrics.json")["train_seconds"] for c in CASES3 for n in NOISES for sd in SEEDS]
    n3 = len(t3)
    nh1 = len(NOISES)
    cfg = lambda k, what: JNUM(a1, ("config", k), "d" if "steps" in k or k == "n_collocation" else g3, what)  # noqa: E731
    settle = JNUM(cfg3, ("config", "settle_steps"), "d", "Step 3 settle steps")
    s = d.new("Training setup", "Method", (
        "Sensors are evenly spaced and avoid the pins. Noise is Gaussian with standard deviation given as a "
        "percentage of the maximum deflection. Step 1 used 0.01, 0.3 and 1 %; Steps 2 and 3 used 0, 0.3 and 1 %. "
        "Collocation points are where the beam equation is enforced: 256 random points, drawn fresh at every Adam "
        "step so the network cannot memorise a grid; L-BFGS uses a fixed grid of 512 points because it needs a "
        "deterministic loss. Warm-up fits only the deflection to the data, so the PDE does not distort E while w "
        "is still random. Step 3 adds a grid search for start values of the damage parameters, and a settle stage "
        "where w is fitted to the physics with the damage frozen; without it, damages drifted to the supports in "
        "the pilot. Times are the mean wall-clock time per run on a laptop CPU with 4 threads, one training at a "
        "time. A Step 3 run contains two trainings (K = 1 and K = 2)."))
    rows5 = [["Item", "Setting"],
             ["Sensors", f"{n_sens} deflection sensors, evenly spaced, x = 0.02 … 0.98"],
             ["Noise (σ, % of max w)", "Step 1: " + ", ".join(NUM(v, nz, rel(S1), "Step 1 noise level (args.noise)") for v in noise_s1)
              + "     Steps 2–3: " + ", ".join(NUM(v, nz, rel(S3), "Step 2-3 noise level") for v in NOISES)],
             ["Collocation points", f"{cfg('n_collocation', 'collocation points per Adam step')} random, resampled every Adam step; "
              f"L-BFGS on {NUM(2 * jget(a1, ('config', 'n_collocation')), 'd', 'beam_pinn/train.py (2 × n_collocation)', 'L-BFGS fixed points')} fixed points"],
             ["Schedule", f"warm-up {cfg('warmup_steps', 'warm-up steps')} Adam steps (w only) → Adam "
              f"{cfg('adam_steps', 'Adam steps')} steps → L-BFGS ≤ {cfg('lbfgs_steps', 'L-BFGS max iterations')} iterations"],
             ["Learning rate (Adam)", f"{cfg('lr', 'initial lr')} → {cfg('lr_final', 'final lr')}, exponential decay"],
             ["Step 3 additions", f"start-value grid scan + {settle} settle steps; K = 1 and K = 2 both trained"],
             ["Runs", f"Step 1: {NUM(len(S1_RUNS), 'd', rel(S1), 'Step 1 runs used')}   ·   Step 2: "
              f"{NUM(len(t2), 'd', rel(S2), 'Step 2 runs')} (seed 0)   ·   Step 3: {NUM(n3, 'd', rel(S3), 'Step 3 runs')} "
              f"(= {NUM(len(CASES3), 'd', rel(S3), 'Step 3 cases')} cases × {NUM(len(NOISES), 'd', rel(S3), 'noise levels')} "
              f"noise × {NUM(len(SEEDS), 'd', rel(S3), 'seeds')} seeds) + {NUM(nh1, 'd', rel(S3H1), 'extra Step 2 PINN runs on step30')}"],
             ["Hardware, time per run", f"laptop CPU, {NUM(4, 'd', 'PINNs 3RD CASE/run_param_study.py torch.set_num_threads(4)', 'CPU threads')} "
              f"threads: {NUM(np.mean(t1) / 60, '.1f', 'outputs/step1_experiments/*/train.log (last timestamp)', 'Step 1 mean minutes per run')} min "
              f"(Step 1), {NUM(np.mean(t2) / 60, '.1f', 'PINNs 2ND CASE/outputs/runs/*/metrics.json :: train_seconds', 'Step 2 mean minutes per run')} min "
              f"(Step 2), {NUM(np.mean(t3) / 60, '.1f', 'PINNs 3RD CASE/outputs/runs/*/metrics.json :: train_seconds', 'Step 3 mean minutes per run')} min (Step 3)"]]
    d.table(s, LM, TOP + 0.15, CW, rows5, [3.0, CW - 3.0], size=16, row_h=0.56)
    for row in d.slides[-1].shapes[-1].table.rows:
        row.cells[1].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT

    # ---------------- 6. Step 1 deflection ----------------
    wr = [JNUM(m1[k], ("metrics", "w_rel_l2"), pct(2) if jget(m1[k], ("metrics", "w_rel_l2")) > 1e-3 else pct(4),
               f"Step 1 w rel L2 error, {k}") for k in S1_RUNS[:3]]
    nl = [NUM(r1[k]["noise"], nz, rel(m1[k]) + " :: args.noise", "noise level")
          for k in S1_RUNS[:3]]
    s = d.new("Step 1 · Deflection fit vs exact solution", "Step 1: smooth E(x)", (
        "Left: the PINN deflection (blue) on top of the exact manufactured solution (dashed) and the 40 noisy "
        "readings at 1 % noise. Right: the difference between PINN and exact deflection, times 1000, for the three "
        "noise levels. There is no finite-element model in this work; the reference is the exact solution of the "
        "manufactured problem, which is stronger than an FEA comparison because it has no discretisation error. "
        f"Relative L2 errors of w: {wr[0]} at {nl[0]} noise, {wr[1]} at {nl[1]}, {wr[2]} at {nl[2]}. "
        "Fitting w is the easy part. E depends on the second derivative of w, so an error that is invisible in w "
        "can still be large in E, which is what the next slide shows."))
    d.picture(s, fig_s1_deflection(r1), LM, TOP, CW, 4.55)
    d.takeaway(s, [f"PINN deflection matches the exact solution: relative L2 error {wr[0]}, {wr[1]}, {wr[2]} "
                   f"at {nl[0]}, {nl[1]}, {nl[2]} noise.",
                   "The deflection is easy; the stiffness depends on its curvature, which is where the error grows."])

    # ---------------- 7. Step 1 E(x) ----------------
    rows = [["Noise", "E error, whole", "E error, interior", "max |ΔE|"]]
    for k in S1_RUNS[:3]:
        rows.append([NUM(r1[k]["noise"], nz, rel(m1[k]) + " :: args.noise", "noise"),
                     JNUM(m1[k], ("metrics", "E_rel_l2"), pct(1), f"E rel L2 whole, {k}"),
                     JNUM(m1[k], ("metrics", "E_rel_l2_identifiable_region"), pct(1), f"E rel L2 interior, {k}"),
                     JNUM(m1[k], ("metrics", "E_max_abs_err"), ".2f", f"E max abs error, {k}")])
    s = d.new("Step 1 · Identified stiffness E(x) vs true", "Step 1: smooth E(x)", (
        "True stiffness: a linear grading from 1 to 1.5 with a sine bump and dip, dashed. The three blue lines are "
        "the PINN at three noise levels, darker is less noise. Grey bands mark where the bending moment is below "
        "10 % of its maximum, next to the supports; there E has very little effect on the deflection, so it is "
        "weakly identifiable. The table gives relative L2 errors over the whole beam and over the interior "
        "(outside the grey bands), and the largest absolute error in E. "
        f"The error grows with noise: {rows[1][1]}, {rows[2][1]}, {rows[3][1]}. The largest absolute errors are at the "
        "supports, as the physics predicts. At the lowest noise the shape, including the bump and the dip, is "
        "recovered; what remains is a small offset. All Step 1 runs use the smoothness weight 0.01 here; the "
        "choice is on the next-but-one slide."))
    d.picture(s, fig_s1_E(r1), LM, TOP, 7.6, 4.55)
    d.table(s, 8.3, TOP + 0.6, 4.5, rows, [0.95, 1.2, 1.25, 1.1], size=14, row_h=0.5)
    d.text(s, 8.3, TOP + 2.75, 4.5, 1.2, "Relative L2 error vs the exact E(x); interior = outside the grey bands. "
           "Smoothness weight λ_reg = 0.01.", size=12.5, color=INK2)
    d.takeaway(s, [f"Shape of E(x) recovered at all noise levels; error {rows[1][1]} → {rows[3][1]} as noise rises "
                   f"from {rows[1][0]} to {rows[3][0]}.",
                   "Largest errors next to the supports, where the bending moment, and so the information on E, vanishes."])

    # ---------------- 8. Step 1 loss ----------------
    lg = r1[k1]["log"]
    i_adam = lg["stage"].index("adam")
    pde0 = NUM(lg["pde"][i_adam], ".3g", rel(r1[k1]["dir"] / "train.log") + " first [adam] line", "PDE term at start of joint Adam")
    pde1 = NUM(lg["pde"][-1], ".3g", rel(r1[k1]["dir"] / "train.log") + " last line", "PDE term at last log")
    dat1 = NUM(lg["data"][-1], ".3g", rel(r1[k1]["dir"] / "train.log") + " last line", "data term (chi2 per sensor) at last log")
    bc1 = NUM(lg["bc"][-1], ".3g", rel(r1[k1]["dir"] / "train.log") + " last line", "BC term at last log")
    e_a0 = NUM(lg["eerr"][i_adam] / 100, pct(1), rel(r1[k1]["dir"] / "train.log"), "E error at start of Adam")
    e_mx = NUM(lg["eerr"][lg["stage"].index("adam"):].max() / 100, pct(1), rel(r1[k1]["dir"] / "train.log"), "max E error during Adam/L-BFGS")
    s = d.new("Step 1 · Loss convergence, each term (1 % noise)", "Step 1: smooth E(x)", (
        "Each panel is one weighted loss term over the optimiser steps, on a log scale, for the 1 % noise run with "
        "smoothness weight 0.01. Dotted lines mark the stages: warm-up (data and boundary terms only), joint Adam "
        "(all terms), L-BFGS polish. "
        f"The PDE term is large when it is switched on at the start of Adam ({pde0}) and falls to {pde1}. The data "
        f"term ends at {dat1}: it is a chi-square per sensor, so the ideal value is about 1. A value below 1 means "
        "the network has absorbed part of the noise. That absorbed noise is what leaks into E. "
        f"The boundary term ends at {bc1}. "
        f"Also visible in the log: the E error rises from {e_a0} to {e_mx} when the PDE term is switched on, and "
        "only L-BFGS brings it back down."))
    d.picture(s, fig_s1_loss(r1), LM, TOP, CW, 4.55)
    d.takeaway(s, [f"PDE term falls from {pde0} to {pde1} once it is switched on; all terms settle in the L-BFGS stage.",
                   f"Data term ends at {dat1} per sensor (ideal ≈ 1): the fit absorbs some noise, which then leaks into E."])

    # ---------------- 9. Step 1 reg ----------------
    names = ["noise_0.01_reg_1e-3", "noise_0.01_reg_1e-2", "noise_0.01_reg_3e-2", "noise_0.01_reg_1e-1"]
    er = {k: JNUM(m1[k], ("metrics", "E_rel_l2"), pct(1), f"E rel L2 whole, {k}") for k in names}
    lr_ = {k: NUM(r1[k]["reg"], g3, rel(m1[k]) + " :: args.w_reg", "λ_reg") for k in names}
    s = d.new("Step 1 · Choosing the smoothness weight λ_reg (1 % noise)", "Step 1: smooth E(x)", (
        "The smoothness prior penalises the slope of E. It is needed because near the supports the data say almost "
        "nothing about E. Left: identified E(x) for four prior weights at 1 % noise. Right: relative L2 error of E "
        "over the whole beam and over the interior, against the weight on a log axis. "
        f"Too small ({lr_[names[0]]}): noise in the curvature turns into wiggles and offsets in E, error "
        f"{er[names[0]]}. Best at {lr_[names[1]]} ({er[names[1]]}). Larger weights flatten E and lose the bump and dip: "
        f"{er[names[2]]} at {lr_[names[2]]}, {er[names[3]]} at {lr_[names[3]]}. This is a classic bias-variance "
        "trade-off. 0.01 was then used for Steps 1 and 2. This sweep is for one noise draw only."))
    d.picture(s, fig_s1_reg(r1), LM, TOP, CW, 4.55)
    d.takeaway(s, [f"λ_reg = {lr_[names[1]]} gives the lowest E error ({er[names[1]]}); {lr_[names[0]]} lets noise into E "
                   f"({er[names[0]]}), {lr_[names[3]]} over-smooths ({er[names[3]]}).",
                   "Used for Steps 1–2; it is tuned for a smooth E, which matters for sharp damage in Step 2."])

    # ---------------- 10. Cases & methods ----------------
    sp0 = s2_dir("mid30", 0.0) / "metrics.json"
    fw = JNUM(sp0, ("pinn", "spots", 0, "fwhm"), ".3f", "true damage FWHM (Gaussian, Steps 2-3)")
    tau = NUM(TAU, pct(0), "PINNs 2ND CASE/beam_damage/metrics.py TAU", "detection threshold")
    mt = NUM(MATCH_TOL, g3, "PINNs 2ND CASE/beam_damage/metrics.py MATCH_TOL", "hit tolerance")
    s30 = ALL_BY_NAME["step30"].spots[0]
    s = d.new("Steps 2–3 · Test cases, detection rule, comparison methods", "Steps 2–3: damage", (
        "Seven test cases, true damage d(x) = 1 − E/E0. Healthy beam for false alarms; a mid-span damage of 10, 30 "
        "and 50 % severity; 30 % close to a support at x = 0.1; two damages at 0.3 (30 %) and 0.7 (20 %); and in Step 3 "
        "a non-Gaussian smoothed step of 30 % between x = 0.45 and 0.55, to test what happens when the parametric "
        "model has the wrong shape. Grey bands are the support zones within 0.1 L of a pin. "
        "The detection rule is fixed in advance and applied identically to every method: any region where the "
        "identified d exceeds 5 % is a detection; its peak gives location and severity; its full width at half "
        "maximum gives the width; a detection within 0.1 L of a true centre is a hit, otherwise a false alarm. "
        "The baseline is the classic curvature method: smooth the data with a spline, take central finite-difference "
        "curvature at the sensors, then E = M / w''. The parametric least-squares fit (LSQ) fits the same parametric "
        "model as the Step 3 PINN directly to the data using the exact beam solution and no network; it shows what "
        "the data alone can support. The Step 2 PINN and the baseline are given the true E0; the parametric methods "
        "estimate it."))
    d.picture(s, fig_cases(), LM, TOP, CW, 2.2)
    d.text(s, LM, 3.65, CW, 3.3, [
        f"Damage: Gaussian dip, true width (FWHM) {fw} L; step30: plateau over x = "
        f"{NUM(s30.center - s30.half_width, '.2f', 'PINNs 3RD CASE/param_damage/cases.py STEP30', 'step30 start')}–"
        f"{NUM(s30.center + s30.half_width, '.2f', 'PINNs 3RD CASE/param_damage/cases.py STEP30', 'step30 end')} (non-Gaussian)",
        f"Detection: d̂ > {tau}; location = peak, severity = peak value, width = FWHM; hit if within {mt} L of a true centre",
        "Baseline: smoothing spline → central finite-difference curvature w″ → E = M / w″",
        "Step 2 PINN: Step 1 networks and loss, smoothness prior; true E₀ given",
        "Step 3: parametric PINN, and parametric LSQ = same model fitted with the exact beam solution, no network",
    ], size=17, bullets=True, space=6)

    # ---------------- 11. Step 2 profiles ----------------
    loc = []
    sev = []
    for c in ("mid30", "mid50"):
        for n in NOISES:
            sp_ = jload(s2_dir(c, n) / "metrics.json")["pinn"]["spots"][0]
            loc.append((sp_["loc_err"], s2_dir(c, n)))
            sev.append((sp_["sev_pred"] / sp_["severity"], s2_dir(c, n)))
    lmin, lmax = min(loc), max(loc)
    smin, smax = min(sev), max(sev)
    L_lo = NUM(lmin[0], ".3f", rel(lmin[1]) + "/metrics.json :: pinn.spots[0].loc_err", "Step 2 PINN min location error, mid30/mid50")
    L_hi = NUM(lmax[0], ".3f", rel(lmax[1]) + "/metrics.json :: pinn.spots[0].loc_err", "Step 2 PINN max location error, mid30/mid50")
    S_lo = NUM(smin[0], pct(0), rel(smin[1]) + "/metrics.json :: sev_pred/severity", "Step 2 PINN min severity ratio")
    S_hi = NUM(smax[0], pct(0), rel(smax[1]) + "/metrics.json :: sev_pred/severity", "Step 2 PINN max severity ratio")
    sup = jload(s2_dir("support30", 0.0) / "metrics.json")["pinn"]
    sup_fa = [f for f in sup["false_alarms"]] + [sp_ for sp_ in sup["spots"] if sp_["detected"]]
    bmax = max(jload(s2_dir(c, n) / "metrics.json")["baseline"]["background_max_abs"] for c in CASES2 for n in NOISES)
    bmax_s = NUM(bmax, ".0f", rel(S2) + "/*/metrics.json :: baseline.background_max_abs (max)", "Step 2 baseline worst artefact")
    s = d.new("Step 2 · Damage profiles: PINN vs curvature baseline", "Steps 2–3: damage", (
        "Rows: three cases, mid-span 30 %, two damages, and 30 % near a support. Columns: noise 0, 0.3 and 1 %. Dashed: "
        "true damage. Green: Step 2 PINN. Vermillion squares: the finite-difference baseline at the sensor positions; "
        "triangles at the frame edge mean the baseline value is off the scale. Dotted line: the 5 % detection threshold. "
        f"For mid-span damage of 30 % and 50 % the PINN location error is {L_lo} to {L_hi} L at every noise level, but "
        f"the peak depth is only {S_lo} to {S_hi} of the truth and the dip is much wider. The reason: 40 deflection "
        "sensors mostly see how much stiffness is missing over a region, not how concentrated the loss is; the "
        "smoothness prior tuned on Step 1 also flattens sharp dips. "
        "Near the support both methods fail to localise: the PINN piles the damage up at the pin. The baseline divides "
        "by a curvature that goes to zero at the supports, so it produces huge spurious values there, up to "
        f"{bmax_s} in d. The 10 % damage was missed by both methods at every noise level (not shown)."))
    d.picture(s, fig_s2_grid(), LM, TOP, CW, 4.6)
    d.takeaway(s, [f"Mid-span damage ≥ 30 %: located within {L_lo}–{L_hi} L at all noise levels, but only {S_lo}–{S_hi} "
                   "of the true depth, and too wide.",
                   f"Damage near a support is not localised; the baseline blows up there (|d̂| up to {bmax_s})."])

    # ---------------- 12. Step 3 profiles ----------------
    rr = ratio_records()
    lsq0 = jload(s3_dir("mid30", 0.0, 0) / "metrics.json")["param_lsq"]["spots"][0]
    lsq_sev0 = NUM(lsq0["sev_pred"], pct(0), rel(s3_dir("mid30", 0.0, 0)) + "/metrics.json :: param_lsq.spots[0].sev_pred", "LSQ severity mid30 0 % seed 0")
    lsq_fw0 = NUM(lsq0["fwhm_pred"], ".3f", rel(s3_dir("mid30", 0.0, 0)) + "/metrics.json :: param_lsq.spots[0].fwhm_pred", "LSQ FWHM mid30 0 % seed 0")
    two_c = []
    for sd in SEEDS:
        pp = jload(s3_dir("two", 0.0, sd) / "metrics.json")["param_pinn"]
        if int(pp["K"]) == 2:
            two_c += [(abs(c_ - t), s3_dir("two", 0.0, sd)) for c_, t in zip(sorted(pp["params"]["c"]), (0.3, 0.7))]
    two_err = max(two_c)
    two_err_s = NUM(two_err[0], ".3f", rel(two_err[1]) + "/metrics.json :: |param_pinn.params.c − true c| (max over seeds)",
                    "two-damage 0 %: worst centre error of the parametric PINN parameters")
    s = d.new("Step 3 · Parametric damage model: profiles over 3 noise seeds", "Steps 2–3: damage", (
        "Same layout as before, now for mid30, two damages and the non-Gaussian step. Blue: the parametric PINN, one "
        "line per noise seed. Orange dash-dot: the parametric least-squares fit without a network, one line per seed. "
        "Green: the Step 2 PINN for comparison (seed 0 only). "
        "The parametric PINN lines lie close together: it gives a stable answer, but still shallower and wider than "
        f"the truth. LSQ is exact at 0 % noise for the Gaussian cases ({lsq_sev0} severity, {lsq_fw0} L width on mid30), "
        "but at 0.3 and 1 % noise its seeds scatter widely, from narrow and deep to wide and shallow. That scatter "
        "means the data themselves cannot tell those shapes apart. "
        "Two damages at 0 % noise: the PINN's fitted parameters put both centres within "
        f"{two_err_s} L of the truth in every seed, but its two wide humps overlap above 5 %, so the profile rule "
        "counts them as one detection. At 1 % noise the information criterion keeps only one damage."))
    d.picture(s, fig_s3_grid(), LM, TOP, CW, 4.6)
    d.takeaway(s, [f"Parametric PINN: consistent across seeds, but shallow and wide. LSQ: exact at 0 % ({lsq_sev0}, {lsq_fw0} L), scattered at 0.3–1 %.",
                   f"Two damages at 0 %: both PINN centres within {two_err_s} L, but the wide profiles merge into one detection."])

    # ---------------- 13. Ratios ----------------
    def mean_range(meth, noises):
        best = []
        for c in ["mid30", "mid50", "step30"]:
            for n in noises:
                vals, _ = rr[(c, n, meth)]
                if vals:
                    best.append((np.mean([v[0] for v in vals]), c, n))
        return min(best), max(best)

    def fmt_rng(meth, noises, what):
        lo_, hi_ = mean_range(meth, noises)
        src = f"{rel(S3)} + {rel(S2)} metrics.json :: spots[0].sev_pred/severity, mean over detected seeds"
        return (NUM(lo_[0], pct(0), src + f" [{lo_[1]}, {noise_label(lo_[2])}]", f"{what} min mean severity ratio"),
                NUM(hi_[0], pct(0), src + f" [{hi_[1]}, {noise_label(hi_[2])}]", f"{what} max mean severity ratio"))

    pp_lo, pp_hi = fmt_rng("param", NOISES[1:], "param PINN 0.3-1 %")
    h1_lo, h1_hi = fmt_rng("h1", NOISES[1:], "H1 PINN 0.3-1 %")
    lsq_all = [(v[0], c, n) for c in ["mid30", "mid50", "step30"] for n in NOISES[1:] for v in rr[(c, n, "lsq")][0]]
    lq_lo = NUM(min(lsq_all)[0], pct(0), f"{rel(S3)}/*/metrics.json :: param_lsq severity ratio, single seed [{min(lsq_all)[1]}, {noise_label(min(lsq_all)[2])}]", "LSQ min single-seed severity ratio 0.3-1 %")
    lq_hi = NUM(max(lsq_all)[0], pct(0), f"{rel(S3)}/*/metrics.json :: param_lsq severity ratio, single seed [{max(lsq_all)[1]}, {noise_label(max(lsq_all)[2])}]", "LSQ max single-seed severity ratio 0.3-1 %")
    s = d.new("Step 3 · Severity and width vs truth, all methods", "Steps 2–3: damage", (
        "Top row: identified severity divided by the true severity; bottom row: identified width (FWHM) divided by the "
        "true width. 1 is perfect, dashed line. Log axis, so a factor of 2 too high and a factor of 2 too low look "
        "equally far away. Columns: three single-damage cases; x-axis: noise level. Marker = mean over the seeds in "
        "which the damage was detected, bar = minimum to maximum over seeds; a small fraction like 2/3 means it was "
        "detected in 2 of 3 seeds; a cross at the bottom means never detected. The Step 2 PINN has only seed 0, so it "
        "has no bar. "
        f"At 0.3 and 1 % noise the parametric PINN reaches {pp_lo} to {pp_hi} of the true severity on average, against "
        f"{h1_lo} to {h1_hi} for the Step 2 PINN, with a small seed spread. Its widths are still too large. "
        f"LSQ is centred near 1 but single seeds range from {lq_lo} to {lq_hi} of the true severity. This is the "
        "honest picture: at 0.3 % noise and above, 40 deflection sensors do not determine the width of a damage, so a "
        "method either scatters (LSQ) or is biased (PINN)."))
    d.picture(s, fig_s3_ratios(rr), LM, TOP, CW, 4.55)
    d.takeaway(s, [f"At 0.3–1 % noise the parametric PINN reaches {pp_lo}–{pp_hi} of the true severity (Step 2 PINN: {h1_lo}–{h1_hi}), still too wide.",
                   f"LSQ is unbiased on average but single seeds range {lq_lo}–{lq_hi}: the data do not fix width and depth separately."])

    # ---------------- 14. False alarms ----------------
    fa = false_alarm_table()
    tot = {m: (sum(fa[m][n][0] for n in NOISES), sum(fa[m][n][1] for n in NOISES), max(fa[m][n][2] for n in NOISES))
           for m in fa}
    srcs = {"h1": f"{rel(S2)} + {rel(S3H1)} metrics.json :: pinn", "base": f"{rel(S3)} metrics.json :: baseline",
            "lsq": f"{rel(S3)} metrics.json :: param_lsq", "param": f"{rel(S3)} metrics.json :: param_pinn"}
    F = {m: (NUM(tot[m][0], "d", srcs[m] + ".n_false (sum)", f"{m} false alarms total"),
             NUM(tot[m][1], "d", srcs[m] + " (run count)", f"{m} runs"),
             NUM(tot[m][2], ".2f" if tot[m][2] < 10 else ".0f", srcs[m] + ".background_max_abs (max)", f"{m} worst artefact"))
         for m in fa}
    s = d.new("Robustness to noise: false alarms and artefacts", "Steps 2–3: damage", (
        "Left: false alarms per run at each noise level, for all seven cases; the label on each bar is alarms over runs. "
        "Right: the largest identified |d| away from any true damage, in the worst run at each noise level, on a log "
        "scale. Methods: vermillion baseline, green Step 2 PINN (seed 0 runs of Step 2 plus three runs on the step "
        f"case), orange parametric LSQ, blue parametric PINN. Totals: baseline {F['base'][0]} alarms in {F['base'][1]} "
        f"runs, Step 2 PINN {F['h1'][0]} in {F['h1'][1]}, LSQ {F['lsq'][0]} in {F['lsq'][1]}, parametric PINN "
        f"{F['param'][0]} in {F['param'][1]}. Worst artefacts: baseline {F['base'][2]}, Step 2 PINN {F['h1'][2]}, LSQ "
        f"{F['lsq'][2]}, parametric PINN {F['param'][2]}. The baseline's problem is division by a curvature that "
        "vanishes at the supports. The PINNs stay bounded because the PDE, the smooth network and E > 0 hold them together."))
    d.picture(s, fig_false_alarms(fa), LM, TOP, CW, 4.5)
    d.takeaway(s, [f"False alarms: parametric PINN {F['param'][0]} in {F['param'][1]} runs, Step 2 PINN {F['h1'][0]} in {F['h1'][1]}, "
                   f"baseline {F['base'][0]} in {F['base'][1]}.",
                   f"Worst artefact: parametric PINN {F['param'][2]} vs baseline {F['base'][2]}: the PINNs stay bounded at every noise level."])

    # ---------------- 15. chi2 ----------------
    cr = chi2_records()
    def cnum(c, key, what):  # noqa: E301
        vals = [cr[(c, sd)][key] for sd in SEEDS]
        return (NUM(min(vals), ".0f", f"{rel(S3)}/{c}_noise0pct_seed*/ (computed: exact w of fit_K{cr[(c, 0)]['K']}.npz E vs fields.npz sensors)"
                    if key == "exact" else f"{rel(S3)}/{c}_noise0pct_seed*/metrics.json :: param_pinn.fits.K.chi2_sum", f"{c} {what} min"),
                NUM(max(vals), ".0f", f"{rel(S3)}/{c}_noise0pct_seed*/ (computed: exact w of fit_K{cr[(c, 0)]['K']}.npz E vs fields.npz sensors)"
                    if key == "exact" else f"{rel(S3)}/{c}_noise0pct_seed*/metrics.json :: param_pinn.fits.K.chi2_sum", f"{c} {what} max"))
    src_ex = f"{rel(S3)}/<case>_noise0pct_seed*/ computed: exact w of fit_K<K>.npz E vs fields.npz sensors, ÷ metrics.json param_pinn.fits.K.chi2_sum"
    ratios = {k: cr[k]["exact"] / cr[k]["net"] for k in cr}
    big = [k for k in cr if ratios[k] >= 2]
    small = [k for k in cr if ratios[k] < 2]
    n_big = NUM(len(big), "d", src_ex, "runs where exact/net chi2 ratio ≥ 2")
    n_all = NUM(len(cr), "d", src_ex, "runs in the check (4 cases × 3 seeds)")
    rb_lo = NUM(min(ratios[k] for k in big), ".1f", src_ex, "min ratio among those runs")
    rb_hi = NUM(max(ratios[k] for k in big), ".0f", src_ex, "max ratio")
    sm_txt = " and ".join(f"{c} seed {sd} (K = {cr[(c, sd)]['K']}, ratio "
                          f"{NUM(ratios[(c, sd)], '.1f', src_ex, f'ratio {c} seed {sd}')})" for c, sd in small)
    net_hi = NUM(max(cr[k]["net"] for k in cr), ".0f", f"{rel(S3)}/*_noise0pct_seed*/metrics.json :: param_pinn.fits.K.chi2_sum (max)", "w-net chi2 max")
    ex_hi = NUM(max(cr[k]["exact"] for k in cr), ".0f", src_ex + " (max)", "exact-forward chi2 max")
    lsq_mx = NUM(max(cr[k]["lsq"] for k in cr), ".2g", f"{rel(S3)}/*_noise0pct_seed*/metrics.json :: param_lsq.fits.K.chi2_sum (max)", "LSQ chi2 max at 0 %")
    pdew = W("pde")
    s = d.new("Step 3 · Why the PINN stays biased at 0 % noise", "Steps 2–3: damage", (
        "A consistency check computed from the saved results. At 0 % noise, for four cases and three seeds each, with "
        "the number of damages chosen by the information criterion. Blue dot: chi-square of the PINN's own w-network "
        "against the 40 sensors. Purple diamond: chi-square of the exact deflection that the PINN's identified E would "
        "produce, computed here by integrating w'' = M/E twice with the support conditions. The line between them is "
        "the gap for that run. Dashed line: chi-square = 40, a misfit of one sigma per sensor, sigma being the 0.1 % "
        f"floor. In {n_big} of {n_all} runs the exact deflection of the reported E fits the data {rb_lo} to {rb_hi} "
        "times worse than the network does: the network's w is not the deflection of the E it reports. The PDE is only a "
        f"soft penalty with weight {pdew}, about 3 % tolerance, enough slack for the network to fit the data with a "
        "curvature the smeared E cannot produce. "
        f"The exceptions are {sm_txt}: there the two agree, so in those runs the bias is not explained by the soft PDE; "
        "at the 0.1 % floor a slightly wider, shallower damage is still consistent with the data. "
        f"For comparison, the LSQ fit, which uses the exact beam solution, reaches chi-square of at most {lsq_mx} and "
        "recovers the Gaussian damages exactly. Highest values on the plot: network "
        f"{net_hi}, exact {ex_hi}."))
    d.picture(s, fig_chi2(cr), LM, TOP, CW, 4.5)
    d.takeaway(s, [f"In {n_big} of {n_all} runs the exact deflection of the identified E fits {rb_lo}–{rb_hi}× worse than the PINN's own w.",
                   f"So at 0 % noise the soft PDE penalty (weight {pdew}) is the main limit; the exact-model LSQ reaches χ² ≤ {lsq_mx}."])

    # ---------------- 16. Limitations ----------------
    lsq_fw = [jload(s3_dir(c, 0.01, sd) / "metrics.json")["param_lsq"]["spots"][0] for c in ("mid30", "mid50", "step30") for sd in SEEDS]
    lsq_fw = [x_["fwhm_pred"] for x_ in lsq_fw if x_["detected"]]
    fw_lo = NUM(min(lsq_fw), ".3f", f"{rel(S3)}/{{mid30,mid50,step30}}_noise1pct_seed*/metrics.json :: param_lsq.spots[0].fwhm_pred (min)", "LSQ FWHM min at 1 %")
    fw_hi = NUM(max(lsq_fw), ".3f", f"{rel(S3)}/{{mid30,mid50,step30}}_noise1pct_seed*/metrics.json :: param_lsq.spots[0].fwhm_pred (max)", "LSQ FWHM max at 1 %")
    sup3 = [jload(s3_dir("support30", n, sd) / "metrics.json")["param_pinn"]["spots"][0] for n in NOISES for sd in SEEDS]
    sup3 = [x_["x_pred"] for x_ in sup3 if x_["detected"]]
    sp_lo = NUM(min(sup3), ".3f", f"{rel(S3)}/support30_*/metrics.json :: param_pinn.spots[0].x_pred (min)", "support30 param PINN peak position min")
    sp_hi = NUM(max(sup3), ".3f", f"{rel(S3)}/support30_*/metrics.json :: param_pinn.spots[0].x_pred (max)", "support30 param PINN peak position max")
    s = d.new("Limitations and sources of error", "Discussion", (
        "Scope first: everything is one-dimensional, synthetic, one load case, deflection sensors only, with the "
        "damage shape mostly from the same family as the model; the step case is the only test of a wrong shape. "
        f"Identifiability: at 1 % noise the LSQ widths for single damages range from {fw_lo} to {fw_hi} L across seeds "
        "and cases, while the truth is 0.071 or 0.10. With 40 deflection sensors a narrow deep dip and a wide shallow "
        "one fit equally well; no damage model can fix that, only more information. "
        "Method: the soft PDE penalty limits the PINN's resolution even without noise (previous slide). "
        f"Supports: the moment vanishes at a pin; for the damage at x = 0.1 the parametric PINN peak sits at x = {sp_lo} "
        f"to {sp_hi}. "
        "Statistics: Steps 1 and 2 have one noise draw per setting, so differences of a few percent there are not "
        "significant; Step 3 has three seeds, which gives ranges, not confidence intervals. The profile-based detection "
        "rule merges overlapping wide damages."))
    d.text(s, LM, TOP + 0.15, CW, 5.3, [
        "Scope: 1-D Euler–Bernoulli beam, synthetic data, one uniform load case, deflection sensors only",
        f"Identifiability: at 1 % noise, 40 deflections do not fix the damage width (LSQ widths {fw_lo}–{fw_hi} L across seeds)",
        "Method: soft PDE penalty lets the w-network fit data the identified E cannot reproduce (bias at 0 % noise)",
        f"Supports: moment → 0 at a pin; damage at x = 0.1 is placed at x = {sp_lo}–{sp_hi} by the parametric PINN",
        "Statistics: one noise draw in Steps 1–2, three seeds in Step 3; profile-based detection merges overlapping damages",
    ], size=21, bullets=True, space=20)

    # ---------------- 17. Conclusions ----------------
    s = d.new("Conclusions and future work", "Discussion", (
        "Conclusions in one breath: a PINN recovers a smooth stiffness profile from 40 noisy deflections, with errors "
        "that follow the physics, small in the interior and large at the supports. For damage it locates moderate and "
        "severe damage reliably and, unlike the curvature method, never blows up. The parametric damage model makes the "
        "answer stable and improves severity at realistic noise, but severity and width stay biased: the data cannot "
        "fix the width at 0.3 % noise and above, and the soft PDE penalty limits resolution at 0 % noise. "
        "Future work follows directly from those two limits: make the physics exact, for example with an augmented "
        "Lagrangian on the PDE or by computing w from E exactly; and add information: more sensors, slope sensors "
        "(inclinometers) near the supports, or a second load case. Count damages from the fitted parameters instead of "
        "the profile. Then move to the thesis target: composite structures, starting with a composite beam and then "
        "plates with layer-wise stiffness, where the same inverse approach would identify ply or region stiffness."))
    d.text(s, LM, TOP + 0.1, 6.0, 0.5, "Conclusions", size=20, bold=True, color=ACCENT)
    d.text(s, LM, TOP + 0.65, 6.0, 4.9, [
        f"Smooth E(x) recovered; error {rows[1][1]} → {rows[3][1]} with noise, largest at the supports",
        f"Damage ≥ 30 % at mid-span located within {L_hi} L; no blow-up, unlike the curvature baseline",
        f"Parametric model: stable answers, fewest false alarms ({F['param'][0]} in {F['param'][1]} runs)",
        "Severity and width stay biased: data-limited at ≥ 0.3 % noise, mainly PDE-limited at 0 %",
    ], size=19, bullets=True, space=16)
    d.text(s, 6.95, TOP + 0.1, 5.9, 0.5, "Future work", size=20, bold=True, color=ACCENT)
    d.text(s, 6.95, TOP + 0.65, 5.9, 4.9, [
        "Exact physics: augmented-Lagrangian PDE, or w computed from E",
        "More information: denser sensors, inclinometers near the supports, a second load case",
        "Count damages from the fitted parameters, not the profile",
        "Extend to composite structures: composite beams, then laminated plates with layer-wise stiffness",
    ], size=19, bullets=True, space=16)

    d.finish(out_pptx)
    return d


# --------------------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------------------
STRUCTURAL = [  # digit-containing labels that are not results; each is listed in number_sources.md
    (r"\b\d+ / \d+\b", "slide number"), (r"Reg\. no\. \S+", "registration number (personal_info.local.json)"),
    (re.escape(DATE), "build date"), (r"Steps? [123](?:–[123])?", "step label"), (r"Steps 1 and 2", "step label"),
    (r"Steps 2 and 3", "step label"), (r"Steps 1–2", "step label"), (r"K = [12]", "number of damages"),
    (r"1-D", "dimension"), (r"Objective [123]", "objective label"), (r"step30|mid10|mid30|mid50|support30", "case name"),
    (r"x = 0\.02 … 0\.98", "sensor span (beam_pinn/data.py linspace(0.02, 0.98))"),
    (r"x = 0 and 1|x = 0, 1|x = 0\.1\b|0\.3 \(30 %\) and 0\.7 \(20 %\)|10, 30 and 50 %|30 % close|30 % between x = 0\.45 and 0\.55|30 % near",
     "case definition (beam_damage/cases.py, param_damage/cases.py)"),
    (r"\b0\.071 or 0\.10\b|\b0\.071\b|\b0\.10\b", "true damage widths (cases.py)"),
    (r"within 0\.1 L|0\.1 L", "support zone / hit tolerance (metrics.py)"),
    (r"0\.1 % floor|0\.1 % of the maximum deflection|0\.1 % σ floor|σ = 0\.1 % floor", "σ floor (beam_damage/data.py SIGMA_FLOOR_REL = 1e-3)"),
    (r"about 3 %", "PDE tolerance ε = 1/sqrt(λ_PDE) (beam_pinn/losses.py comment)"),
    (r"10 % of (?:its )?max(?:imum)?|\|M\| < 10 %|\|M\| ≥ 10 % max", "weak-identifiability band (beam_pinn/plotting.py weak_frac=0.1)"),
    (r"0\.01, 0\.3 and 1 %|0, 0\.3 and 1 %|0\.3 and 1 %|0\.3–1 %|≥ 0\.3 %|0\.3 % noise and above|0\.3 %|1 %|0 %",
     "noise levels (args.noise / run folder names)"),
    (r"lambda = 1000|weight 0\.01|0\.01 was|smoothness weight 0\.01|λ_reg = 0\.01", "loss weights (metrics.json config)"),
    (r"chi-square = 40|chi-square per sensor|about 1|≈ 1|40 sensors|40 deflection|40 noisy|times 1000|= 40",
     "sensor count / chi-square scale (metrics.json args.sensors)"),
    (r"256 random points|512 points|4 threads", "training setup (metrics.json config, run_param_study.py)"),
    (r"from 1 to 1\.5", "E(x) grading (beam_pinn/analytical.py E = 1 + x/2 + ...)"),
    (r"factor of 2", "axis explanation"), (r"2/3|2 of 3 seeds", "axis explanation"), (r"x = 0\.1\b", "case definition"),
    (r"one sigma", "words"), (r"w''|M''", "derivative notation"), (r"E0|E₀", "symbol"),
    (r"\bL2\b", "name of the L2 norm"), (r"float64", "number format name"), (r"Line [12]\b", "equation line label"),
    (r"30 % and 50 %", "case definition (mid30, mid50)"),
    (r"−", "minus sign"),
]


def verify(deck: Deck, out_md: Path):
    texts = []
    for i, s in enumerate(deck.slides, 1):
        for sh in s.shapes:
            if sh.name in ("slide_no", "footer"):
                continue
            if sh.has_text_frame:
                texts.append((i, "slide", sh.text_frame.text))
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        texts.append((i, "table", cell.text_frame.text))
        texts.append((i, "notes", s.notes_slide.notes_text_frame.text))
    reg = sorted({r["text"] for r in NUM.rows}, key=len, reverse=True)
    pats = [re.compile(r"(?<![\d.])" + re.escape(r_) + r"(?!\d|\.\d)") for r_ in reg]
    pats += [re.compile(p) for p, _ in STRUCTURAL]
    problems = []
    for i, where, t in texts:
        covered = np.zeros(len(t), bool)
        for pat in pats:
            for m in pat.finditer(t):
                covered[m.start():m.end()] = True
        for m in re.finditer(r"\d+(?:\.\d+)?", t):  # a number counts only if every digit is covered
            if not covered[m.start():m.end()].all():
                problems.append((i, where, t[max(0, m.start() - 45): m.end() + 45].replace("\n", " ")))
    # re-read every file-sourced number
    _JCACHE.clear()
    mism = []
    for r in NUM.rows:
        if r["key"]:
            p, key, scale = r["key"]
            raw = jget(p, key)
            v = int(raw) if isinstance(r["value"], int) else float(raw) * scale
            if v != r["value"]:
                mism.append(r)
    lines = ["# Numbers on the slides and where they come from", "",
             "Generated by `make_ppt.py`. Each row is one number as shown on a slide or in the speaker notes, the full "
             "value it was formatted from, and its source. `::` separates a file from the key inside it. Values marked "
             "*computed* are derived by make_ppt.py from the listed raw files (counts, min/max over runs, ratios, the "
             "exact-forward χ²). Shown values are rounded to the displayed precision.", "",
             "| shown | full value | what | source |", "|---|---|---|---|"]
    seen = set()
    for r in NUM.rows:
        k = (r["text"], r["source"], r["what"])
        if k in seen:
            continue
        seen.add(k)
        lines.append(f"| {r['text']} | {r['value']!r} | {r['what']} | `{r['source']}` |")
    lines += ["", "## Structural numbers (labels, not results)", "", "| pattern | meaning |", "|---|---|"]
    lines += [f"| `{p}` | {m} |" for p, m in STRUCTURAL]
    lines += ["", "## Check results", "",
              f"* digits on slides/notes not covered by a recorded number or structural label: **{len(problems)}**",
              f"* file-sourced numbers that differ when re-read from their file: **{len(mism)}**"]
    for p_ in problems:
        lines.append(f"  * slide {p_[0]} ({p_[1]}): …{p_[2]}…")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return problems, mism


def render(pptx: Path):
    cands = [shutil.which("soffice"), r"C:\Program Files\LibreOffice\program\soffice.exe",
             r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
             str(Path.home() / "AppData/Local/LibreOfficeExtract/lo/program/soffice.exe")]  # no-admin extract
    so = next((c for c in cands if c and Path(c).exists()), None)
    if not so:
        raise SystemExit("LibreOffice (soffice) not found")
    rd = HERE / "render"
    rd.mkdir(exist_ok=True)
    for f in rd.glob("*"):
        f.unlink()
    subprocess.run([so, "--headless", "--convert-to", "pdf", "--outdir", str(rd), str(pptx)], check=True,
                   capture_output=True, timeout=300)
    import pymupdf
    doc = pymupdf.open(rd / (pptx.stem + ".pdf"))
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=110).save(rd / f"slide_{i:02d}.png")
    print(f"rendered {len(doc)} slides -> {rd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="LibreOffice -> PDF -> PNG per slide into render/")
    args = ap.parse_args()
    out = HERE / "results_presentation.pptx"
    deck = build(out)
    problems, mism = verify(deck, HERE / "number_sources.md")
    print(f"deck -> {out}  ({len(deck.slides)} slides)")
    print(f"numbers recorded: {len(NUM.rows)}; uncovered digits: {len(problems)}; re-read mismatches: {len(mism)}")
    for p in problems:
        print(f"  UNCOVERED slide {p[0]} ({p[1]}): ...{p[2]}...")
    if args.render:
        render(out)
    if problems or mism:
        sys.exit(1)


if __name__ == "__main__":
    main()
