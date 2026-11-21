"""Three-stage training: w warm-up -> joint Adam -> joint L-BFGS polish."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .analytical import E_true, I_SECTION, q_load
from .data import Measurements
from .losses import LossWeights, Scales, loss_terms, total_loss
from .model import BeamPINN


@dataclass
class TrainConfig:
    warmup_steps: int = 1000  # stage 1: fit w to data + BCs only (E frozen)
    adam_steps: int = 5000  # stage 2: joint w + E
    lbfgs_steps: int = 1500  # stage 3: second-order polish on a fixed grid
    lr: float = 2e-3
    lr_final: float = 1e-4
    n_collocation: int = 256
    log_every: int = 250
    seed: int = 0
    weights: LossWeights = field(default_factory=LossWeights)


@dataclass
class History:
    step: list[int] = field(default_factory=list)
    terms: dict[str, list[float]] = field(default_factory=lambda: {k: [] for k in ("data", "pde", "bc", "reg")})
    total: list[float] = field(default_factory=list)
    e_rel_l2: list[float] = field(default_factory=list)
    stage_starts: dict[str, int] = field(default_factory=dict)


def e_relative_l2(model: BeamPINN, n: int = 501) -> float:
    """Diagnostic only (uses ground truth; never fed to the optimiser)."""
    xs = torch.linspace(0, 1, n).unsqueeze(1)
    with torch.no_grad():
        return ((model.E(xs) - E_true(xs)).norm() / E_true(xs).norm()).item()


def train(model: BeamPINN, meas: Measurements, cfg: TrainConfig, verbose: bool = True) -> History:
    torch.manual_seed(cfg.seed)
    scales = Scales.from_problem(meas, q_load)
    W = cfg.weights
    hist = History()
    step = 0
    t0 = time.time()

    def log(terms, total, stage):
        hist.step.append(step)
        for k in hist.terms:
            hist.terms[k].append(getattr(W, k) * terms[k].item())  # weighted contribution
        hist.total.append(total.item())
        err = e_relative_l2(model)
        hist.e_rel_l2.append(err)
        if verbose:
            parts = "  ".join(f"{k}={getattr(W, k) * terms[k].item():.3e}" for k in hist.terms)
            print(f"[{stage:6s}] step {step:6d}  total={total.item():.3e}  {parts}  |E err|={err:.2%}  ({time.time() - t0:.0f}s)")

    def sample_collocation():
        # Fresh random points every step: the residual is enforced on the whole
        # domain rather than memorised on a fixed grid (cheap, effective regulariser).
        return torch.rand(cfg.n_collocation, 1)

    # ---- Stage 1: warm-up w only ------------------------------------------------
    # E is identified through the curvature w''. If w starts as a random function,
    # the PDE term would "explain" its garbage curvature by distorting E. So first
    # get w roughly right from the data, then let the physics refine both.
    hist.stage_starts["warmup"] = step
    opt = torch.optim.Adam(model.w_net.parameters(), lr=cfg.lr)
    active = ("data", "bc")
    for _ in range(cfg.warmup_steps):
        opt.zero_grad()
        terms = loss_terms(model, meas, sample_collocation(), q_load, scales, I_SECTION)
        loss = total_loss(terms, W, active)
        loss.backward()
        opt.step()
        if step % cfg.log_every == 0:
            log(terms, loss, "warmup")
        step += 1

    # ---- Stage 2: joint Adam ----------------------------------------------------
    hist.stage_starts["adam"] = step
    active = ("data", "pde", "bc", "reg")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.adam_steps, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    for _ in range(cfg.adam_steps):
        opt.zero_grad()
        terms = loss_terms(model, meas, sample_collocation(), q_load, scales, I_SECTION)
        loss = total_loss(terms, W, active)
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0:
            log(terms, loss, "adam")
        step += 1

    # ---- Stage 3: L-BFGS polish -------------------------------------------------
    # Adam stalls at ~1e-3-level residuals on stiff 4th-order problems; L-BFGS uses
    # curvature information and typically gains another order of magnitude.
    hist.stage_starts["lbfgs"] = step
    if cfg.lbfgs_steps > 0:
        x_fixed = torch.linspace(0, 1, 2 * cfg.n_collocation).unsqueeze(1)
        opt = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=cfg.lbfgs_steps, history_size=50,
            tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe",
        )
        n_eval = [0]

        def closure():
            nonlocal step
            opt.zero_grad()
            terms = loss_terms(model, meas, x_fixed, q_load, scales, I_SECTION)
            loss = total_loss(terms, W, active)
            loss.backward()
            if n_eval[0] % 50 == 0:
                log(terms, loss, "lbfgs")
            n_eval[0] += 1
            step += 1
            return loss

        opt.step(closure)
        terms = loss_terms(model, meas, x_fixed, q_load, scales, I_SECTION)
        log(terms, total_loss(terms, W, active), "final")

    return hist
