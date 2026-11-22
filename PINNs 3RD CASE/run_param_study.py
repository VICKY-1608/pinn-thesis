"""Step 3: parametric damage model study.

    python "PINNs 3RD CASE/run_param_study.py"                  # full study, resumable
    python "PINNs 3RD CASE/run_param_study.py" --summary-only   # rebuild tables/figures
    python "PINNs 3RD CASE/run_param_study.py" --cases mid30 --noises 0.01 --seeds 0   # pilot

Per (case, noise, seed):
  * parametric PINN, K = 1 and K = 2 (two trainings), K picked by BIC
  * parametric least squares without a network (K = 1, 2, BIC), seconds
  * Step 2 curvature baseline, seconds
Plus, once: Step 2's H1 PINN on the new non-Gaussian case (seed 0, 3 noise levels),
so that every case has a Step 2 comparison. Step 2's own outputs are only read.

Trainings run strictly ONE AT A TIME in this process, 4 threads. Each finished
training is saved immediately (fit_K*.json); re-running skips finished work.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEP2 = ROOT / "PINNs 2ND CASE"
sys.path[:0] = [str(HERE), str(STEP2), str(ROOT)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import beam_pinn  # noqa: E402,F401  (float64 default)
from beam_damage.baseline import curvature_baseline  # noqa: E402
from beam_damage.cases import E0 as E0_TRUE  # noqa: E402
from beam_damage.data import as_numpy, loss_sigma, make_measurements  # noqa: E402
from beam_damage.metrics import evaluate  # noqa: E402

from param_damage.cases import ALL_BY_NAME, ALL_CASES, STEP30  # noqa: E402
from param_damage.lsq import forward_w, fit_lsq  # noqa: E402
from param_damage.model import ParamPINN, gaussian_d  # noqa: E402
from param_damage.plotting import plot_errorbars, plot_grid, plot_run  # noqa: E402
from param_damage.select import bic, select_K  # noqa: E402
from param_damage.trainer import ParamConfig, train_param  # noqa: E402

torch.set_num_threads(4)

NOISES = [0.01, 0.003, 0.0]
SEEDS = [0, 1, 2]
N_SENSORS = 40
X_EVAL = np.linspace(0, 1, 2001)
H1_OUT = HERE / "outputs" / "h1_reference"  # Step 2 H1 PINN on the new case only


def _load_step2_module():
    spec = importlib.util.spec_from_file_location("run_damage_study", STEP2 / "run_damage_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(4)
    return mod


def run_dir(out: Path, case: str, noise: float, seed: int) -> Path:
    return out / "runs" / f"{case}_noise{noise * 100:g}pct_seed{seed}"


def h1_dir(case: str, noise: float) -> Path:
    base = H1_OUT if case == STEP30.name else STEP2 / "outputs"
    return base / "runs" / f"{case}_noise{noise * 100:g}pct"


_trapz = getattr(np, "trapezoid", None) or np.trapz


def area(x, d):
    return float(_trapz(d, x))


# ---------------------------------------------------------------------------------
def fit_pinn(case, meas, sig, K, seed, cfg, d: Path) -> dict:
    """One parametric-PINN training (cached in fit_K{K}.json / .npz)."""
    jpath = d / f"fit_K{K}.json"
    if jpath.exists():
        return json.loads(jpath.read_text())
    torch.manual_seed(seed)
    model = ParamPINN(K)
    t0 = time.time()
    hist, init = train_param(model, meas, cfg, sig, E_true_fn=case.torch_fn("E"), tag=f"K={K} ")
    secs = time.time() - t0
    with torch.no_grad():
        xt = torch.as_tensor(X_EVAL).unsqueeze(1)
        d_hat = model.e.d(xt).squeeze(1).numpy()
        E_hat = model.E(xt).squeeze(1).numpy()
        w_hat = model.w(xt).squeeze(1).numpy()
        chi2_mean = (((model.w(meas.x) - meas.w_obs) / sig) ** 2).mean().item()
    rec = {"K": K, "seconds": secs, "params": model.e.physical(), "scan_init": init,
           "chi2_sum": chi2_mean * N_SENSORS, "chi2_mean": chi2_mean,
           "E_rel_l2": float(np.linalg.norm(E_hat - case.E(X_EVAL)) / np.linalg.norm(case.E(X_EVAL))),
           "hist": {"step": hist.step, "terms": hist.terms, "stage_starts": hist.stage_starts,
                    "params": hist.params},
           "config": {k: getattr(cfg, k) for k in ("warmup_steps", "settle_steps", "adam_steps", "lbfgs_steps",
                                                   "lr", "lr_e")}}
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"fit_K{K}.npz", d=d_hat, E=E_hat, w=w_hat)
    jpath.write_text(json.dumps(rec, indent=1))
    p = rec["params"]
    print(f"  K={K} done in {secs / 60:.1f} min  chi2/N={chi2_mean:.2f}  E0={p['E0']:.3f}  "
          f"c={np.round(p['c'], 3).tolist()} s={np.round(p['s'], 3).tolist()} fwhm={np.round(p['fwhm'], 3).tolist()}",
          flush=True)
    return rec


def _method_record(case, x, d_hat, extra: dict) -> dict:
    m = evaluate(case, x, d_hat)
    m.update(extra)
    m["area_pred"] = area(x, d_hat)
    m["area_true"] = area(X_EVAL, case.d(X_EVAL))
    return m


def run_one(case, noise, seed, out: Path, cfg: ParamConfig) -> None:
    d = run_dir(out, case.name, noise, seed)
    meas = make_measurements(case, N_SENSORS, noise, seed)
    sx, sw = as_numpy(meas)
    sig = loss_sigma(meas)

    # --- baseline (Step 2, unchanged; known E0) ---
    base = curvature_baseline(sx, sw, sig)
    bx_f = np.linspace(base["x"][0], base["x"][-1], 1001)
    bd_f = np.interp(bx_f, base["x"], base["d"])

    # --- parametric least squares, no network ---
    l1 = fit_lsq(sx, sw, sig, 1)
    l2 = fit_lsq(sx, sw, sig, 2, prev=np.array(l1["p"]))
    lsq = {1: l1, 2: l2}
    K_l = select_K({K: f["chi2_sum"] for K, f in lsq.items()}, N_SENSORS)
    fl = lsq[K_l]
    d_lsq = gaussian_d(X_EVAL, fl["c"], fl["s"], fl["sigma"])

    # --- parametric PINN: K = 1 and K = 2 ---
    fits = {K: fit_pinn(case, meas, sig, K, seed, cfg, d) for K in (1, 2)}
    K_p = select_K({K: f["chi2_sum"] for K, f in fits.items()}, N_SENSORS)
    arr = {K: dict(np.load(d / f"fit_K{K}.npz")) for K in (1, 2)}
    d_pinn = arr[K_p]["d"]

    def slim(f):
        return {k: v for k, v in f.items() if k != "hist"}

    res = {
        "case": case.name, "description": case.description, "noise": noise, "seed": seed,
        "sigma": meas.sigma, "sigma_loss": sig, "n_sensors": N_SENSORS,
        "train_seconds": sum(f["seconds"] for f in fits.values()),
        "param_pinn": _method_record(case, X_EVAL, d_pinn, {
            "K": K_p, "E0": fits[K_p]["params"]["E0"], "params": fits[K_p]["params"],
            "bic": {K: bic(f["chi2_sum"], K, N_SENSORS) for K, f in fits.items()},
            "fits": {K: slim(f) for K, f in fits.items()}}),
        "param_lsq": _method_record(case, X_EVAL, d_lsq, {
            "K": K_l, "E0": fl["E0"], "params": fl,
            "bic": {K: bic(f["chi2_sum"], K, N_SENSORS) for K, f in lsq.items()}, "fits": lsq}),
        "baseline": _method_record(case, bx_f, bd_f, {"E0": E0_TRUE}),
    }
    d.mkdir(parents=True, exist_ok=True)
    fields = dict(x=X_EVAL, d_true=case.d(X_EVAL), w_true=case.w(X_EVAL), sx=sx, sw=sw,
                  bx=base["x"], bd=base["d"], d_lsq=d_lsq, w_lsq=forward_w(np.array(fl["p"]), K_l, X_EVAL),
                  d_pinn=d_pinn, w_pinn=arr[K_p]["w"], d_pinn_K1=arr[1]["d"], d_pinn_K2=arr[2]["d"],
                  K_pinn=K_p, K_lsq=K_l)
    np.savez(d / "fields.npz", **fields)
    h = fits[K_p]["hist"]
    plot_run(fields, SimpleNamespace(step=h["step"], terms=h["terms"], stage_starts=h["stage_starts"]),
             f"{case.description} · noise {noise:.1%} · seed {seed}", d / "result.png")
    (d / "metrics.json").write_text(json.dumps(res, indent=1))  # written last = "run complete"
    pp = res["param_pinn"]
    print(f"  => PINN picks K={K_p} (BIC {pp['bic'][1]:.1f} vs {pp['bic'][2]:.1f}); LSQ picks K={K_l}; "
          f"total {res['train_seconds'] / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------------
def _fmt_range(v, fmt="{:.3f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    if len(v) == 1:
        return fmt.format(v[0])
    return f"{fmt.format(np.mean(v))} [{fmt.format(min(v))}–{fmt.format(max(v))}]"


METHODS = [("h1_pinn", "H1 PINN (Step 2)"), ("baseline", "Baseline"),
           ("param_lsq", "Param. LSQ"), ("param_pinn", "Param. PINN")]


def summarize(out: Path, cases, noises, seeds) -> None:
    fields, h1_fields, rows, ebar = {}, {}, [], []
    n_done = 0
    for case in cases:
        for n in noises:
            per = {m: [] for m, _ in METHODS}  # method -> list of metric dicts (one per seed)
            for s in seeds:
                mp = run_dir(out, case.name, n, s) / "metrics.json"
                if mp.exists():
                    r = json.loads(mp.read_text())
                    fields[(case.name, n, s)] = dict(np.load(mp.parent / "fields.npz"))
                    for m in ("baseline", "param_lsq", "param_pinn"):
                        per[m].append(r[m])
                    n_done += 1
            hp = h1_dir(case.name, n) / "metrics.json"
            if hp.exists():
                hr = json.loads(hp.read_text())
                hm = hr["pinn"]
                x = np.linspace(0, 1, 2001)
                hf = dict(np.load(hp.parent / "fields.npz"))
                hm["area_pred"], hm["area_true"] = area(hf["x"], hf["d_pinn"]), area(x, case.d(x))
                per["h1_pinn"].append(hm)
                h1_fields[(case.name, n)] = hf
            for m, mlabel in METHODS:
                recs = per[m]
                if not recs:
                    continue
                spots = case.spots or [None]
                for j, sp in enumerate(spots):
                    ss = [rec["spots"][j] for rec in recs] if sp else []
                    det = [x for x in ss if x["detected"]]
                    first = j == 0
                    rows.append({
                        "case": case.name, "noise": f"{n:.1%}", "method": mlabel, "seeds": len(recs),
                        "damage_at": f"{sp.center:.2f}" if sp else "–",
                        "found": f"{len(det)}/{len(recs)}" if sp else "–",
                        "location_error": _fmt_range([x["loc_err"] for x in det]),
                        "severity_pred": _fmt_range([x["sev_pred"] for x in det], "{:.0%}"),
                        "severity_true": f"{sp.severity:.0%}" if sp else "–",
                        "fwhm_pred": _fmt_range([x["fwhm_pred"] for x in det]),
                        "fwhm_true": f"{sp.fwhm:.3f}" if sp else "–",
                        "false_alarms": ", ".join(str(rec["n_false"]) for rec in recs) if first else "",
                        "background_max_abs_d": _fmt_range([rec["background_max_abs"] for rec in recs]) if first else "",
                        "d_rmse": _fmt_range([rec["d_rmse"] for rec in recs]) if first else "",
                        "area_pred_true": (f"{_fmt_range([rec['area_pred'] for rec in recs], '{:.4f}')} / "
                                           f"{recs[0]['area_true']:.4f}") if first else "",
                        "E0_hat": _fmt_range([rec.get("E0", E0_TRUE) for rec in recs]) if first and m.startswith("param") else "",
                        "K_chosen": ", ".join(str(rec["K"]) for rec in recs) if first and m.startswith("param") else "",
                    })
                    if sp:
                        ebar.append({"label": f"{case.name} @ {sp.center:g}", "noise": n, "method": m,
                                     "sev_ratio": [x["sev_pred"] / sp.severity for x in det],
                                     "fwhm_ratio": [x["fwhm_pred"] / sp.fwhm for x in det if x["fwhm_pred"] > 0]})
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
        "# Parametric damage model: summary\n\n"
        "Values are `mean [min–max]` over the seeds in which the damage was detected (`found` = k of n seeds). "
        "H1 PINN = Step 2 result, seed 0 only. Baseline and H1 PINN are given the true E0; the parametric methods "
        "estimate it. `false_alarms` lists one count per seed; `K_chosen` lists the BIC choice per seed. "
        "`area` = ∫ d dx over the beam. Detection threshold 5 %.\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    plot_grid(fields, h1_fields, cases, noises, seeds, out / "summary_grid.png")
    plot_errorbars(ebar, noises, out / "summary_errorbars.png")
    print(f"summary -> {out / 'summary.md'}  ({n_done} runs)", flush=True)


# ---------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    p.add_argument("--cases", nargs="*", default=[c.name for c in ALL_CASES])
    p.add_argument("--noises", nargs="*", type=float, default=NOISES)
    p.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    p.add_argument("--quick", action="store_true", help="short schedule, for smoke tests only")
    p.add_argument("--skip-h1", action="store_true", help="do not run the Step 2 H1 PINN on step30")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    cases = [ALL_BY_NAME[c] for c in args.cases]
    cfg = ParamConfig()
    if args.quick:
        cfg.warmup_steps, cfg.settle_steps, cfg.adam_steps, cfg.lbfgs_steps = 200, 200, 600, 50

    if not args.summary_only:
        if not args.skip_h1 and STEP30 in cases and not args.quick:
            step2 = None
            for n in args.noises:
                if (h1_dir(STEP30.name, n) / "metrics.json").exists():
                    continue
                step2 = step2 or _load_step2_module()
                print(f"[H1 reference] step30 noise {n:.1%}  ({time.strftime('%H:%M:%S')})", flush=True)
                step2.run_one(STEP30, n, H1_OUT, quick=False, seed=0)
        todo = [(c, n, s) for s in args.seeds for n in args.noises for c in cases]
        t_start, n_new = time.time(), 0
        for i, (case, n, s) in enumerate(todo, 1):
            if (run_dir(args.out, case.name, n, s) / "metrics.json").exists():
                print(f"[{i}/{len(todo)}] {case.name} noise {n:.1%} seed {s}: already done, skipping")
                continue
            print(f"[{i}/{len(todo)}] {case.name} noise {n:.1%} seed {s}  ({time.strftime('%H:%M:%S')})", flush=True)
            run_one(case, n, s, args.out, cfg)
            n_new += 1
            left = sum(not (run_dir(args.out, c.name, nn, ss) / "metrics.json").exists() for c, nn, ss in todo)
            per = (time.time() - t_start) / n_new
            print(f"  ETA: {left} runs left, ~{left * per / 3600:.1f} h at {per / 60:.1f} min/run", flush=True)
            summarize(args.out, cases, args.noises, args.seeds)
    summarize(args.out, cases, args.noises, args.seeds)


if __name__ == "__main__":
    main()
