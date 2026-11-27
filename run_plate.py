"""Phase 2, Step 1: forward 2D plane-stress PINN (orthotropic lamina).

    python run_plate.py --problem mms --form mixed                  # A: manufactured solution
    python run_plate.py --problem mms --form displacement --weighting lra
    python run_plate.py --problem hole --material glass             # B: plate with hole vs FE
    python run_plate.py ... --quick                                 # smoke test

Every run writes outputs/plate/<problem>_<material>_<form>_<weighting>_seed<k>[_tag]/ with
config.json, history.json, metrics.json, fields.npz, model.pt, fields.png, loss_history.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import plate_pinn  # noqa: F401  (float64)
from plate_pinn.losses import LossWeights
from plate_pinn.material import CARBON_EPOXY, GLASS_EPOXY
from plate_pinn.memory import memory_mb
from plate_pinn.metrics import FIELDS, errors, make_exact_eval, predict
from plate_pinn.model import PlatePINN
from plate_pinn.plotting import plot_fields, plot_history
from plate_pinn.problems import hole_problem, mms_problem
from plate_pinn.train import TrainConfig, train

MATERIALS = {"carbon": CARBON_EPOXY, "glass": GLASS_EPOXY}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problem", choices=["mms", "hole"], default="mms")
    p.add_argument("--material", choices=list(MATERIALS), default="carbon")
    p.add_argument("--theta", type=float, default=0.0, help="ply angle (deg) of the fibre axis from x")
    p.add_argument("--form", choices=["mixed", "displacement"], default="mixed")
    p.add_argument("--weighting", choices=["fixed", "lra", "ntk"], default="fixed")
    p.add_argument("--seed", type=int, default=0)
    d = TrainConfig()
    p.add_argument("--adam", type=int, default=d.adam_steps)
    p.add_argument("--lbfgs", type=int, default=d.lbfgs_steps)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--n-int", type=int, default=d.n_interior)
    p.add_argument("--n-bc", type=int, default=d.n_boundary)
    p.add_argument("--n-int-lbfgs", type=int, default=d.n_interior_lbfgs)
    p.add_argument("--n-bc-lbfgs", type=int, default=d.n_boundary_lbfgs)
    p.add_argument("--width", type=int, default=d.width)
    p.add_argument("--depth", type=int, default=d.depth)
    w = LossWeights()
    p.add_argument("--w-eq", type=float, default=w.eq)
    p.add_argument("--w-const", type=float, default=w.const)
    p.add_argument("--w-bcu", type=float, default=w.bc_u)
    p.add_argument("--w-bct", type=float, default=w.bc_t)
    p.add_argument("--hole-frac", type=float, default=0.3, help="fraction of interior points near the hole")
    p.add_argument("--fe-ref", type=Path, default=None, help="FE reference .npz (hole problem)")
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--quick", action="store_true", help="short run for smoke testing")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("outputs/plate"))
    return p


def run_name(a) -> str:
    th = f"_th{a.theta:g}" if a.theta else ""
    tag = f"_{a.tag}" if a.tag else ""
    q = "_quick" if a.quick else ""
    return f"{a.problem}_{a.material}{th}_{a.form}_{a.weighting}_seed{a.seed}{tag}{q}"


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    lam = MATERIALS[a.material]

    if a.problem == "mms":
        prob = mms_problem(lam, a.theta)
    else:
        prob = hole_problem(lam, a.theta, hole_frac=a.hole_frac)

    cfg = TrainConfig(
        adam_steps=500 if a.quick else a.adam, lbfgs_steps=100 if a.quick else a.lbfgs, lr=a.lr,
        n_interior=a.n_int, n_boundary=a.n_bc, n_interior_lbfgs=a.n_int_lbfgs, n_boundary_lbfgs=a.n_bc_lbfgs,
        weighting=a.weighting, weights=LossWeights(a.w_eq, a.w_const, a.w_bcu, a.w_bct),
        log_every=50 if a.quick else a.log_every, seed=a.seed, width=a.width, depth=a.depth,
    )
    model = PlatePINN(a.form, prob.domain.bbox, prob.scales, cfg.width, cfg.depth)

    # Reference solution on an evaluation grid (exact for MMS, FE for the hole problem).
    X, Y, mask, xy_eval = prob.domain.grid(101)
    if a.problem == "mms":
        ref = {k: v.detach() for k, v in prob.exact(xy_eval).items()}
        ref_label = "exact"
    else:
        from plate_pinn.fem import load_reference
        ref, ref_label = load_reference(a.fe_ref, xy_eval), "FE"
    eval_fn = make_exact_eval(prob) if a.problem == "mms" else (
        lambda m: errors(predict(m, xy_eval, prob.C_field), ref))

    out = a.out / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    print(f"run -> {out}\nscales {prob.scales}\nconfig {cfg.as_dict()}", flush=True)
    t0 = time.time()
    hist = train(model, prob, cfg, eval_fn)
    wall = time.time() - t0

    pred = predict(model, xy_eval, prob.C_field)
    mem = memory_mb()
    metrics = {"rel_l2": errors(pred, ref), "wall_time_s": wall,
               "memory_mb": {"peak_rss": mem["peak"], "final_rss": mem["rss"], "final_private": mem["private"],
                             "rss_first_log": hist.rss_mb[0], "rss_max_logged": max(hist.rss_mb)},
               "final_terms": {k: v[-1] for k, v in hist.terms.items()},
               "final_lambdas": {k: v[-1] for k, v in hist.lambdas.items()}}
    if a.problem == "hole":
        from plate_pinn.fem import scf_metrics
        metrics.update(scf_metrics(model, prob, a.fe_ref))

    # Grid fields for plots / later comparison.
    def to_grid(d):
        g = {}
        for k in FIELDS:
            arr = np.full(mask.shape, np.nan)
            arr[mask.numpy()] = d[k].squeeze(1).numpy()
            g[k] = arr
        return g

    gref, gpred = to_grid(ref), to_grid(pred)
    title = f"{run_name(a)}   " + "  ".join(f"{k}: {metrics['rel_l2'][k]:.2e}" for k in FIELDS)
    plot_fields(X.numpy(), Y.numpy(), mask.numpy(), gref, gpred, out / "fields.png", ref_label, title=title)
    plot_history(hist, out / "loss_history.png", title=run_name(a))

    np.savez_compressed(out / "fields.npz", X=X.numpy(), Y=Y.numpy(), mask=mask.numpy(),
                        **{f"ref_{k}": v for k, v in gref.items()}, **{f"pinn_{k}": v for k, v in gpred.items()})
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps({
        "argv": sys.argv, "args": {k: str(v) for k, v in vars(a).items()}, "train": cfg.as_dict(),
        "problem": {"name": prob.name, "scales": prob.scales, "scaling": prob.scaling.as_dict(), **prob.meta},
    }, indent=2))
    (out / "history.json").write_text(json.dumps(hist.__dict__))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\nrelative L2 errors:")
    for k, v in metrics["rel_l2"].items():
        print(f"  {k:8s} {v:.3e}")
    print(f"peak RSS {mem['peak']:.0f} MB (first log {hist.rss_mb[0]:.0f} MB, max logged {max(hist.rss_mb):.0f} MB)")
    print(f"wall time {wall:.0f}s  ->  {out}")
    return metrics


if __name__ == "__main__":
    main()
