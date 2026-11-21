"""Entry point: generate data, train the PINN, plot predicted vs true E(x).

    python run_inverse.py                 # full run (~ a few minutes on CPU)
    python run_inverse.py --quick         # smoke test
    python run_inverse.py --noise 0.03    # harder: 3 % noise
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from beam_pinn.analytical import check_boundary_conditions
from beam_pinn.data import make_measurements
from beam_pinn.losses import LossWeights
from beam_pinn.model import BeamPINN
from beam_pinn.plotting import plot_results
from beam_pinn.train import TrainConfig, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensors", type=int, default=40)
    p.add_argument("--noise", type=float, default=0.01, help="noise std relative to max|w|")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=TrainConfig.warmup_steps)
    p.add_argument("--adam", type=int, default=TrainConfig.adam_steps)
    p.add_argument("--lbfgs", type=int, default=TrainConfig.lbfgs_steps)
    p.add_argument("--w-pde", type=float, default=LossWeights.pde)
    p.add_argument("--w-bc", type=float, default=LossWeights.bc)
    p.add_argument("--w-reg", type=float, default=LossWeights.reg)
    p.add_argument("--quick", action="store_true", help="short run for smoke testing")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args()

    check_boundary_conditions()
    torch.manual_seed(args.seed)

    meas = make_measurements(args.sensors, args.noise, args.seed)
    model = BeamPINN()
    cfg = TrainConfig(
        warmup_steps=300 if args.quick else args.warmup,
        adam_steps=1000 if args.quick else args.adam,
        lbfgs_steps=50 if args.quick else args.lbfgs,
        seed=args.seed,
        weights=LossWeights(pde=args.w_pde, bc=args.w_bc, reg=args.w_reg),
    )
    hist = train(model, meas, cfg)

    metrics = plot_results(model, meas, hist, args.out / "results.png")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "metrics.json").write_text(json.dumps({"metrics": metrics, "config": asdict(cfg),
                                                       "args": {k: str(v) for k, v in vars(args).items()}}, indent=2))
    print("\n" + "\n".join(f"{k:32s} {v:.4%}" if "rel" in k else f"{k:32s} {v:.4f}" for k, v in metrics.items()))
    print(f"figure -> {args.out / 'results.png'}")


if __name__ == "__main__":
    main()
