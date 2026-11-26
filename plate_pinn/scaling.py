"""Non-dimensionalisation of plane-stress elasticity.

Physical problem:  div(sigma) + b = 0,  sigma = C eps(u),  u = u_bar on G_u,  sigma.n = t_bar on G_t.

Choose three reference values:

    L      length          (plate: quarter-model width; MMS: square side)
    sigma0 stress          (plate: far-field applied traction)
    E_ref  modulus         (E1: fibre modulus, so the fibre-direction strain is O(1) in hat units)

and define hatted variables

    x^ = x / L            u^ = u * E_ref / (sigma0 L)     (u_ref = sigma0 L / E_ref)
    s^ = s / sigma0       C^ = C / E_ref                   b^ = b L / sigma0
    t^ = t / sigma0       eps^ = eps * E_ref / sigma0      (= grad^ u^)

Substituting, every equation keeps its form with hats on:

    div^(s^) + b^ = 0,     s^ = C^ eps^(u^),     u^ = u_bar^,     s^.n = t^

so the PINN solves the hatted problem, and results are mapped back with `to_physical`.
Relative L2 errors are invariant under this scaling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class Scaling:
    L: float = 1.0
    sigma0: float = 1.0
    E_ref: float = 1.0

    @property
    def u_ref(self) -> float:
        return self.sigma0 * self.L / self.E_ref

    @property
    def eps_ref(self) -> float:
        return self.sigma0 / self.E_ref

    @property
    def b_ref(self) -> float:
        return self.sigma0 / self.L

    def C_hat(self, C: torch.Tensor) -> torch.Tensor:
        return C / self.E_ref

    def to_physical(self, fields: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ref = {"x": self.L, "y": self.L, "u": self.u_ref, "v": self.u_ref,
               "sxx": self.sigma0, "syy": self.sigma0, "sxy": self.sigma0}
        return {k: v * ref.get(k, 1.0) for k, v in fields.items()}

    def as_dict(self) -> dict:
        return {**asdict(self), "u_ref": self.u_ref, "eps_ref": self.eps_ref, "b_ref": self.b_ref}
