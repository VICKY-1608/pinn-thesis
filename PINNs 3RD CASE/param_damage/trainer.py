"""Step 2's three-stage training for the parametric PINN, plus the start-value scan.

    1. warm-up   1000 Adam steps, w network only, data + BC           (as Step 2)
    2. scan      grid search for the damage start values (scan.py)    (new, seconds)
    3. settle    1000 Adam steps, w network only, data + PDE + BC,     (new)
                 damage parameters frozen at the scan values
    4. joint     5000 Adam steps, w network + damage parameters        (as Step 2)
    5. polish    up to 1500 L-BFGS iterations on a fixed grid          (as Step 2)

Why "settle": without it the joint stage starts with a w that does not satisfy the
PDE for the scanned E (PDE term ~300, data ~150 in the pilot). The quickest way for
Adam to cut the PDE loss is then to push every damage onto a support, where the
PDE cannot see E. There the gradient on c vanishes and the damage stays (pilot:
two damages, 0.3 % noise, ended at x = 0.02 / 0.96 with chi2 68 vs 28 achievable).
Settling w first makes the joint stage start from a consistent (w, E) pair.

Loss terms and weights are Step 1's (data, PDE, BC), imported unchanged. The H1
smoothness prior is switched off: the parametrisation itself is the prior now.
The damage parameters get their own Adam learning rate (they live in logit space,
where 1e-2 per step is a sensible move; the w network keeps 2e-3).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import torch

from beam_damage.cases import I_SECTION, q_load
from beam_pinn.data import Measurements
from beam_pinn.losses import LossWeights, Scales, loss_terms, total_loss
from beam_pinn.train import History

from .model import ParamPINN
from .scan import scan_init

ACTIVE = ("data", "pde", "bc")


@dataclass
class ParamConfig:
    warmup_steps: int = 1000
    settle_steps: int = 1000
    adam_steps: int = 5000
    lbfgs_steps: int = 1500
    lr: float = 2e-3
    lr_final: float = 1e-4
    lr_e: float = 1e-2  # damage parameters (decays by the same factor as lr)
    n_collocation: int = 256
    log_every: int = 250
    seed: int = 0
    weights: LossWeights = field(default_factory=lambda: LossWeights(reg=0.0))


def train_param(model: ParamPINN, meas: Measurements, cfg: ParamConfig, sigma_loss: float,
                E_true_fn=None, verbose: bool = True, tag: str = "") -> tuple[History, dict]:
    torch.manual_seed(cfg.seed)
    scales = replace(Scales.from_problem(meas, q_load), sigma=sigma_loss)
    W = cfg.weights
    hist = History()
    hist.params = []  # (step, physical params) trajectory
    step = 0
    t0 = time.time()
    xs = torch.linspace(0, 1, 501).unsqueeze(1)
    E_ref = E_true_fn(xs) if E_true_fn else None

    def log(terms, total, stage):
        hist.step.append(step)
        for k in hist.terms:
            hist.terms[k].append(getattr(W, k) * terms[k].item())
        hist.total.append(total.item())
        err = float("nan")
        if E_ref is not None:
            with torch.no_grad():
                err = ((model.E(xs) - E_ref).norm() / E_ref.norm()).item()  # diagnostic only
        hist.e_rel_l2.append(err)
        p = model.e.physical()
        hist.params.append((step, p))
        if verbose and (stage != "lbfgs" or len(hist.step) % 5 == 0):
            ps = " ".join(f"(c={c:.3f} s={s:.2f} w={f:.3f})" for c, s, f in zip(p["c"], p["s"], p["fwhm"]))
            print(f"    {tag}[{stage:6s}] step {step:5d}  total={total.item():.3e}  E0={p['E0']:.3f} {ps}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    def adam(groups, active, n_steps, stage, sched):
        nonlocal step
        opt = torch.optim.Adam(groups)
        lr_s = None
        if sched:
            lr_s = torch.optim.lr_scheduler.ExponentialLR(opt, (cfg.lr_final / cfg.lr) ** (1.0 / max(n_steps, 1)))
        for _ in range(n_steps):
            opt.zero_grad()
            terms = loss_terms(model, meas, torch.rand(cfg.n_collocation, 1), q_load, scales, I_SECTION)
            loss = total_loss(terms, W, active)
            loss.backward()
            opt.step()
            if lr_s:
                lr_s.step()
            if step % cfg.log_every == 0:
                log(terms, loss, stage)
            step += 1

    # 1) warm-up: w only
    hist.stage_starts["warmup"] = step
    adam([{"params": model.w_net.parameters(), "lr": cfg.lr}], ("data", "bc"), cfg.warmup_steps, "warmup", False)

    # 2) start values for the damage parameters
    init = scan_init(model.w, model.e.K)
    model.e.set_physical(init["E0"], init["c"], init["s"], init["sigma"])
    if verbose:
        print(f"    {tag}[scan  ] E0={init['E0']:.3f} c={init['c']} s={init['s']} sigma={init['sigma']} "
              f"score={init['score']:.3e} (K=0: {init['score_K0']:.3e})", flush=True)

    # 3) settle w on the physics with the damage parameters frozen
    hist.stage_starts["settle"] = step
    adam([{"params": model.w_net.parameters(), "lr": cfg.lr}], ACTIVE, cfg.settle_steps, "settle", False)

    # 4) joint Adam
    hist.stage_starts["adam"] = step
    adam([{"params": model.w_net.parameters(), "lr": cfg.lr},
          {"params": model.e.parameters(), "lr": cfg.lr_e}], ACTIVE, cfg.adam_steps, "adam", True)

    # 5) L-BFGS polish
    hist.stage_starts["lbfgs"] = step
    if cfg.lbfgs_steps > 0:
        x_fixed = torch.linspace(0, 1, 2 * cfg.n_collocation).unsqueeze(1)
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_steps, history_size=50,
                                tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
        n_eval = [0]

        def closure():
            nonlocal step
            opt.zero_grad()
            terms = loss_terms(model, meas, x_fixed, q_load, scales, I_SECTION)
            loss = total_loss(terms, W, ACTIVE)
            loss.backward()
            if n_eval[0] % 50 == 0:
                log(terms, loss, "lbfgs")
            n_eval[0] += 1
            step += 1
            return loss

        opt.step(closure)
        terms = loss_terms(model, meas, x_fixed, q_load, scales, I_SECTION)
        log(terms, total_loss(terms, W, ACTIVE), "final")
    return hist, init
