"""Adam (resampled collocation) -> L-BFGS (fixed collocation), with loss weighting schemes.

Weighting (cfg.weighting):

  fixed  lambdas = cfg.weights throughout.
  lra    learning-rate annealing (Wang, Teng and Perdikaris 2021, Alg. 1). Every
         `update_every` Adam steps, for each term i != eq:
             lam_hat_i = max |grad_theta L_eq| / mean |grad_theta L_i|
             lam_i    <- (1 - alpha) lam_i + alpha lam_hat_i
         Means/maxes are taken over the parameters the term actually depends on
         (in the mixed form L_eq does not touch the u, v networks; including those
         structural zeros would bias the mean).
  ntk    NTK-trace weighting (Wang, Yu and Perdikaris 2022). Estimate the mean diagonal
         of each term's NTK block, tr_i = mean_points ||d r_i(x)/d theta||^2, on a random
         subsample of `ntk_points` points per term, then
             lam_i = tr_eq / tr_i          (eq anchored at 1)
         with the same moving average as lra. The paper uses lam_i = sum_j tr_j / tr_i;
         ours differs by a factor common to all terms, which Adam is invariant to.

Adaptive weights are frozen during L-BFGS (a changing objective breaks its line
search and curvature history).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import torch

from .memory import memory_mb
from .losses import TERMS, Batch, LossWeights, loss_terms, sample_batch, scaled_residuals, total_loss
from .model import PlatePINN
from .problems import Problem


@dataclass
class TrainConfig:
    adam_steps: int = 6000
    lbfgs_steps: int = 5000
    lr: float = 1e-3
    lr_final: float = 1e-5
    n_interior: int = 2000
    n_boundary: int = 400
    n_interior_lbfgs: int = 4000
    n_boundary_lbfgs: int = 800
    weighting: str = "fixed"  # fixed | lra | ntk
    weights: LossWeights = field(default_factory=LossWeights)
    update_every: int = 100
    alpha: float = 0.1
    ntk_points: int = 16
    log_every: int = 250
    seed: int = 0
    width: int = 40
    depth: int = 4
    # Residual-based adaptive refinement (RAR, Lu et al. 2021): every rar_every Adam steps, evaluate the
    # interior residual on rar_candidates random points and add the rar_add worst to a persistent pool
    # (at most rar_max, oldest dropped) that is appended to every Adam batch and to the L-BFGS set.
    rar_every: int = 0
    rar_candidates: int = 20000
    rar_add: int = 100
    rar_max: int = 2000
    lbfgs_chunk: int = 0  # >0: restart L-BFGS every lbfgs_chunk iterations on a fresh random set

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class History:
    step: list[int] = field(default_factory=list)
    terms: dict[str, list[float]] = field(default_factory=dict)  # unweighted
    lambdas: dict[str, list[float]] = field(default_factory=dict)
    total: list[float] = field(default_factory=list)
    errors: dict[str, list[float]] = field(default_factory=dict)  # diagnostic (needs a reference)
    stage_starts: dict[str, int] = field(default_factory=dict)
    wall_time: list[float] = field(default_factory=list)
    rss_mb: list[float] = field(default_factory=list)  # resident memory at each log (leak check)
    rar_points: int = 0  # size of the RAR pool at the end of Adam


def _abs_grads_by_term(model: PlatePINN, terms: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    params = [p for p in model.parameters() if p.requires_grad]
    grads = {}
    for k, L in terms.items():
        g = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
        grads[k] = torch.cat([gi.reshape(-1).abs() for gi in g if gi is not None])
    return grads


def lra_targets(model: PlatePINN, terms: dict[str, torch.Tensor]) -> dict[str, float]:
    g = _abs_grads_by_term(model, terms)
    ref = g["eq"].max().item()
    return {k: (1.0 if k == "eq" else ref / max(g[k].mean().item(), 1e-30)) for k in terms}


def ntk_targets(model: PlatePINN, res: dict[str, torch.Tensor], m: int, gen: torch.Generator) -> dict[str, float]:
    params = [p for p in model.parameters() if p.requires_grad]
    tr = {}
    for k, r in res.items():
        r2 = r.reshape(r.shape[0], -1)
        idx = torch.randperm(r2.shape[0], generator=gen)[:m]
        acc = 0.0
        for i in idx.tolist():
            for c in range(r2.shape[1]):
                g = torch.autograd.grad(r2[i, c], params, retain_graph=True, allow_unused=True)
                acc += sum(gi.pow(2).sum().item() for gi in g if gi is not None)
        tr[k] = acc / (len(idx) * r2.shape[1])
    return {k: tr["eq"] / max(tr[k], 1e-30) for k in res}


def train(model: PlatePINN, problem: Problem, cfg: TrainConfig,
          eval_fn: Callable[[PlatePINN], dict[str, float]] | None = None, verbose: bool = True) -> History:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    form = model.form
    names = TERMS[form]
    lam = cfg.weights.as_dict(form)
    hist = History(terms={k: [] for k in names}, lambdas={k: [] for k in names})
    t0 = time.time()
    step = 0

    def log(terms, total, stage):
        hist.step.append(step)
        for k in names:
            hist.terms[k].append(terms[k].item())
            hist.lambdas[k].append(lam[k])
        hist.total.append(total.item())
        hist.wall_time.append(time.time() - t0)
        mem = memory_mb()
        hist.rss_mb.append(mem["rss"])
        msg = ""
        if eval_fn is not None:
            errs = eval_fn(model)
            for k, v in errs.items():
                hist.errors.setdefault(k, []).append(v)
            msg = "  err " + " ".join(f"{k}={v:.2e}" for k, v in errs.items() if not k.endswith("_C"))
        if verbose:
            parts = " ".join(f"{k}={terms[k].item():.2e}" for k in names)
            lams = "" if cfg.weighting == "fixed" else "  lam " + " ".join(f"{lam[k]:.2g}" for k in names)
            print(f"[{stage:5s}] {step:6d} L={total.item():.3e}  {parts}{lams}{msg}  ({time.time() - t0:.0f}s, rss {mem['rss']:.0f} MB)", flush=True)

    pool = torch.zeros(0, 2)

    def rar_update():
        nonlocal pool
        cand = problem.domain.sample_interior(cfg.rar_candidates, gen)
        score = []
        for i in range(0, cand.shape[0], 5000):
            r = scaled_residuals(model, problem, Batch(cand[i:i + 5000], []), form)
            sc = r["eq"].pow(2).sum(1) + (r["const"].pow(2).sum(1) if "const" in r else 0)
            score.append(sc.detach())
        idx = torch.topk(torch.cat(score), cfg.rar_add).indices
        pool = torch.cat([pool, cand[idx]])[-cfg.rar_max:]

    def with_pool(batch):
        return batch if pool.shape[0] == 0 else Batch(torch.cat([batch.interior, pool]), batch.edges)

    # ---- Adam ----------------------------------------------------------------------
    hist.stage_starts["adam"] = 0
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.adam_steps, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    for _ in range(cfg.adam_steps):
        if cfg.rar_every and step > 0 and step % cfg.rar_every == 0:
            rar_update()
        batch = with_pool(sample_batch(problem, cfg.n_interior, cfg.n_boundary, gen))
        res = scaled_residuals(model, problem, batch, form)
        terms = loss_terms(res)
        if cfg.weighting != "fixed" and step % cfg.update_every == 0:
            if cfg.weighting == "lra":
                target = lra_targets(model, terms)
            elif cfg.weighting == "ntk":
                target = ntk_targets(model, res, cfg.ntk_points, gen)
            else:
                raise ValueError(f"unknown weighting {cfg.weighting!r}")
            for k in names:
                lam[k] = target[k] if step == 0 else (1 - cfg.alpha) * lam[k] + cfg.alpha * target[k]
        loss = total_loss(terms, lam)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0:
            log(terms, loss, "adam")
        step += 1

    # ---- L-BFGS ----------------------------------------------------------------------
    # Default: one L-BFGS run on a fixed (Sobol) set. With lbfgs_chunk > 0 the iterations are split into
    # chunks; each chunk starts a new L-BFGS on a freshly drawn random set (+ RAR pool, updated before the
    # chunk when RAR is on). This stops L-BFGS from overfitting one point set (seen with Fourier features).
    hist.stage_starts["lbfgs"] = step
    n_eval = [0]
    chunks = ([cfg.lbfgs_chunk] * (cfg.lbfgs_steps // cfg.lbfgs_chunk) if cfg.lbfgs_chunk > 0 else [cfg.lbfgs_steps])
    fixed = with_pool(sample_batch(problem, cfg.n_interior_lbfgs, cfg.n_boundary_lbfgs, None, cfg.seed))
    for ci, n_it in enumerate(chunks):
        if n_it <= 0:
            continue
        if cfg.lbfgs_chunk > 0:
            if cfg.rar_every and ci > 0:
                rar_update()
            fixed = with_pool(sample_batch(problem, cfg.n_interior_lbfgs, cfg.n_boundary_lbfgs, gen))
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=n_it,
                                max_eval=int(n_it * 1.25), history_size=100,
                                tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def closure():
            nonlocal step
            opt.zero_grad()
            terms = loss_terms(scaled_residuals(model, problem, fixed, form))
            loss = total_loss(terms, lam)
            loss.backward()
            if n_eval[0] % cfg.log_every == 0:
                log(terms, loss, "lbfgs")
            n_eval[0] += 1
            step += 1
            return loss

        opt.step(closure)
    hist.rar_points = int(pool.shape[0])
    terms = loss_terms(scaled_residuals(model, problem, fixed, form))
    log(terms, total_loss(terms, lam), "final")
    return hist
