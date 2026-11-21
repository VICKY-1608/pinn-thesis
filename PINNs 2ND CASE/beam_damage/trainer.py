"""Step 1's three-stage training, parameterised by load and ground truth.

Step 1's beam_pinn.train imports its own analytical load and E directly, so it
cannot be pointed at a new problem without editing it. This is the same algorithm
(warm-up -> joint Adam -> L-BFGS) with the problem passed in. The networks, the
autograd residual and the loss terms are imported from Step 1 unchanged.
"""

from __future__ import annotations

import time
from dataclasses import replace

import torch

from beam_pinn.data import Measurements
from beam_pinn.losses import Scales, loss_terms, total_loss
from beam_pinn.model import BeamPINN
from beam_pinn.train import History, TrainConfig


def train_case(model: BeamPINN, meas: Measurements, q_fn, E_true_fn, cfg: TrainConfig,
               sigma_loss: float, I: float = 1.0, verbose: bool = True) -> History:
    torch.manual_seed(cfg.seed)
    scales = replace(Scales.from_problem(meas, q_fn), sigma=sigma_loss)
    W = cfg.weights
    hist = History()
    step = 0
    t0 = time.time()
    xs = torch.linspace(0, 1, 501).unsqueeze(1)
    E_ref = E_true_fn(xs)

    def log(terms, total, stage):
        hist.step.append(step)
        for k in hist.terms:
            hist.terms[k].append(getattr(W, k) * terms[k].item())
        hist.total.append(total.item())
        with torch.no_grad():
            err = ((model.E(xs) - E_ref).norm() / E_ref.norm()).item()
        hist.e_rel_l2.append(err)
        if verbose and (stage != "lbfgs" or len(hist.step) % 5 == 0):
            print(f"    [{stage:6s}] step {step:5d}  total={total.item():.3e}  |E err|={err:.2%}  ({time.time() - t0:.0f}s)",
                  flush=True)

    def run(params, active, n_steps, stage, sched=False):
        nonlocal step
        opt = torch.optim.Adam(params, lr=cfg.lr)
        lr_s = None
        if sched:
            lr_s = torch.optim.lr_scheduler.ExponentialLR(opt, (cfg.lr_final / cfg.lr) ** (1.0 / max(n_steps, 1)))
        for _ in range(n_steps):
            opt.zero_grad()
            terms = loss_terms(model, meas, torch.rand(cfg.n_collocation, 1), q_fn, scales, I)
            loss = total_loss(terms, W, active)
            loss.backward()
            opt.step()
            if lr_s:
                lr_s.step()
            if step % cfg.log_every == 0:
                log(terms, loss, stage)
            step += 1

    hist.stage_starts["warmup"] = step
    run(model.w_net.parameters(), ("data", "bc"), cfg.warmup_steps, "warmup")
    hist.stage_starts["adam"] = step
    active = ("data", "pde", "bc", "reg")
    run(model.parameters(), active, cfg.adam_steps, "adam", sched=True)

    hist.stage_starts["lbfgs"] = step
    if cfg.lbfgs_steps > 0:
        x_fixed = torch.linspace(0, 1, 2 * cfg.n_collocation).unsqueeze(1)
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_steps, history_size=50,
                                tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
        n_eval = [0]

        def closure():
            nonlocal step
            opt.zero_grad()
            terms = loss_terms(model, meas, x_fixed, q_fn, scales, I)
            loss = total_loss(terms, W, active)
            loss.backward()
            if n_eval[0] % 50 == 0:
                log(terms, loss, "lbfgs")
            n_eval[0] += 1
            step += 1
            return loss

        opt.step(closure)
        terms = loss_terms(model, meas, x_fixed, q_fn, scales, I)
        log(terms, total_loss(terms, W, active), "final")
    return hist
