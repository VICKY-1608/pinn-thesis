"""Field evaluation and relative L2 errors against a reference (exact or FE)."""

from __future__ import annotations

import torch

from .physics import STRESS, evaluate

FIELDS = ("u", "v") + STRESS


def predict(model, xy: torch.Tensor, C_field, chunk: int = 20000) -> dict[str, torch.Tensor]:
    """PINN fields at xy (hatted). Stresses: the network stresses (mixed form) or
    C.eps(u) (displacement form). For the mixed form C.eps(u) is also returned as *_C."""
    parts = []
    for i in range(0, xy.shape[0], chunk):
        e = evaluate(model, xy[i:i + chunk], C_field, model.form)
        out = {"u": e["u"], "v": e["v"]}
        for j, k in enumerate(STRESS):
            out[k] = e["s"][:, j:j + 1]
            if model.form == "mixed":
                out[k + "_C"] = e["s_const"][:, j:j + 1]
        parts.append({k: v.detach() for k, v in out.items()})
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def rel_l2(pred: torch.Tensor, ref: torch.Tensor) -> float:
    return ((pred - ref).norm() / ref.norm()).item()


def errors(pred: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> dict[str, float]:
    out = {k: rel_l2(pred[k], ref[k]) for k in FIELDS}
    for k in STRESS:
        if k + "_C" in pred:
            out[k + "_C"] = rel_l2(pred[k + "_C"], ref[k])
    return out


def make_exact_eval(problem, n: int = 101):
    """eval_fn for training logs: relative L2 errors vs the exact solution on an n x n grid."""
    _, _, _, xy = problem.domain.grid(n)
    ref = {k: v.detach() for k, v in problem.exact(xy).items()}

    def eval_fn(model):
        return errors(predict(model, xy, problem.C_field), ref)

    return eval_fn
