"""Step 2: damage identification study (6 cases x 3 noise levels, PINN vs baseline).

    python "PINNs 2ND CASE/run_damage_study.py"                  # full study, resumable
    python "PINNs 2ND CASE/run_damage_study.py" --summary-only   # rebuild tables/figures
    python "PINNs 2ND CASE/run_damage_study.py" --quick --out <dir> --cases mid30 --noises 0.01

Trainings run strictly ONE AT A TIME in this single process. Each finished run is
saved immediately; re-running skips runs whose metrics.json already exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # Step 1 package (beam_pinn)
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import beam_pinn  # noqa: E402,F401  (float64 default)
from beam_pinn.losses import LossWeights  # noqa: E402
from beam_pinn.model import BeamPINN  # noqa: E402
from beam_pinn.train import TrainConfig  # noqa: E402

from beam_damage.baseline import curvature_baseline  # noqa: E402
from beam_damage.cases import CASES, CASES_BY_NAME, E0, I_SECTION, q_load  # noqa: E402
from beam_damage.data import as_numpy, loss_sigma, make_measurements  # noqa: E402
from beam_damage.metrics import evaluate  # noqa: E402
from beam_damage.plotting import plot_grid, plot_run  # noqa: E402
from beam_damage.trainer import train_case  # noqa: E402

torch.set_num_threads(4)  # keep the laptop responsive (~15 % slower than all cores)

NOISES = [0.01, 0.003, 0.0]
LAMBDA_REG = 1e-2


def run_dir(out: Path, case: str, noise: float) -> Path:
    return out / "runs" / f"{case}_noise{noise * 100:g}pct"


def run_one(case, noise, out: Path, quick: bool, seed: int = 0) -> None:
    d = run_dir(out, case.name, noise)
    meas = make_measurements(case, 40, noise, seed)
    sx, sw = as_numpy(meas)
    sig = loss_sigma(meas)

    # --- baseline (seconds) ---
    base = curvature_baseline(sx, sw, sig)

    # --- PINN ---
    torch.manual_seed(seed)
    model = BeamPINN()
    cfg = TrainConfig(seed=seed, weights=LossWeights(reg=LAMBDA_REG))
    if quick:
        cfg.warmup_steps, cfg.adam_steps, cfg.lbfgs_steps = 200, 600, 50
    t0 = time.time()
    hist = train_case(model, meas, q_load, case.torch_fn("E"), cfg, sigma_loss=sig, I=I_SECTION)
    secs = time.time() - t0

    x = np.linspace(0, 1, 2001)
    with torch.no_grad():
        xt = torch.as_tensor(x).unsqueeze(1)
        E_p = model.E(xt).squeeze(1).numpy()
        w_p = model.w(xt).squeeze(1).numpy()
        chi2 = (((model.w(meas.x) - meas.w_obs) / sig) ** 2).mean().item()
    d_pinn = 1.0 - E_p / E0
    bx_f = np.linspace(base["x"][0], base["x"][-1], 1001)  # baseline only exists between its FD points
    bd_f = np.interp(bx_f, base["x"], base["d"])

    res = {
        "case": case.name, "description": case.description, "noise": noise,
        "sigma": meas.sigma, "sigma_loss": sig, "train_seconds": secs, "data_chi2": chi2,
        "E_rel_l2": float(np.linalg.norm(E_p - case.E(x)) / np.linalg.norm(case.E(x))),
        "pinn": evaluate(case, x, d_pinn),
        "baseline": evaluate(case, bx_f, bd_f),
        "config": {"lambda_reg": LAMBDA_REG, "warmup": cfg.warmup_steps, "adam": cfg.adam_steps,
                   "lbfgs": cfg.lbfgs_steps, "quick": quick},
    }
    d.mkdir(parents=True, exist_ok=True)
    arrays = dict(x=x, d_true=case.d(x), d_pinn=d_pinn, w_true=case.w(x), w_pinn=w_p,
                  bx=base["x"], bd=base["d"], sx=sx, sw=sw)
    np.savez(d / "fields.npz", **arrays)
    plot_run(arrays, hist, f"{case.description} · noise {noise:.1%}", d / "result.png")
    (d / "metrics.json").write_text(json.dumps(res, indent=2))  # written last = "run complete"
    print(f"  done in {secs / 60:.1f} min  |E err|={res['E_rel_l2']:.1%}  chi2={chi2:.2f}", flush=True)


def _fmt_spot(s):
    if not s["detected"]:
        return "missed", "–", "–", "–"
    tr = "≥" if s.get("width_truncated") else ""
    return ("yes", f"{s['loc_err']:.3f}", f"{s['sev_pred']:.0%} / {s['severity']:.0%}",
            f"{tr}{s['fwhm_pred']:.3f} / {s['fwhm']:.3f}")


def summarize(out: Path, cases, noises) -> None:
    rows, runs = [], {}
    for case in cases:
        for n in noises:
            mpath = run_dir(out, case.name, n) / "metrics.json"
            if not mpath.exists():
                continue
            r = json.loads(mpath.read_text())
            runs[(case.name, n)] = dict(np.load(mpath.parent / "fields.npz"))
            for method in ("pinn", "baseline"):
                m = r[method]
                spots = m["spots"] or [None]
                for k, s in enumerate(spots):
                    found, loc, sev, wid = _fmt_spot(s) if s else ("–", "–", "–", "–")
                    rows.append({
                        "case": case.name, "noise": f"{n:.1%}", "method": "PINN" if method == "pinn" else "Baseline",
                        "damage_at": f"{s['center']:.1f}" if s else "–",
                        "found": found, "location_error": loc, "severity_pred_true": sev, "width_pred_true": wid,
                        "false_alarms": (f"{m['n_false']} ({m['n_false_near_support']} near support)" if k == 0 else ""),
                        "background_max_abs_d": f"{m['background_max_abs']:.3f}" if k == 0 else "",
                        "d_rmse": f"{m['d_rmse']:.3f}" if k == 0 else "",
                        "train_min": f"{r['train_seconds'] / 60:.1f}" if (k == 0 and method == "pinn") else "",
                    })
    if not rows:
        print("no finished runs yet")
        return
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (out / "summary.md").write_text(
        "# Damage identification summary\n\nSeverity and width are `predicted / true`. Width = FWHM in units of L "
        "(`≥` = cut off by the end of the evaluated range). Detection threshold 5 %.\n\n" + "\n".join(md) + "\n",
        encoding="utf-8")
    plot_grid(runs, cases, noises, out / "summary_grid.png")
    print(f"summary -> {out / 'summary.md'}, {out / 'summary_grid.png'}  ({len(runs)} runs)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    p.add_argument("--cases", nargs="*", default=[c.name for c in CASES])
    p.add_argument("--noises", nargs="*", type=float, default=NOISES)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    cases = [CASES_BY_NAME[c] for c in args.cases]

    if not args.summary_only:
        todo = [(c, n) for n in args.noises for c in cases]
        for i, (case, n) in enumerate(todo, 1):
            if (run_dir(args.out, case.name, n) / "metrics.json").exists():
                print(f"[{i}/{len(todo)}] {case.name} noise {n:.1%}: already done, skipping")
                continue
            print(f"[{i}/{len(todo)}] {case.name} noise {n:.1%}  ({time.strftime('%H:%M:%S')})", flush=True)
            run_one(case, n, args.out, args.quick)
            summarize(args.out, cases, args.noises)  # keep tables current after every run
    summarize(args.out, cases, args.noises)


if __name__ == "__main__":
    main()
