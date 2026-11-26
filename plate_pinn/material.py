"""Orthotropic lamina: reduced stiffness Q, rotated stiffness Q-bar, stiffness fields.

Plane stress, Voigt order (xx, yy, xy) with ENGINEERING shear strain gamma_xy:

    {s_xx, s_yy, s_xy}^T = Q-bar(theta) . {e_xx, e_yy, g_xy}^T

The physics code never sees Q directly. It asks a *stiffness field*
C(xy) -> (N, 3, 3), so later steps can plug in

    * a laminate:        C = A / h            (A from classical lamination theory)
    * a damage field:    C(xy) = (1 - d(xy)) * Q-bar     (or a per-modulus degradation)

without touching physics.py. Here C is a constant Q-bar(theta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

StiffnessField = Callable[[torch.Tensor], torch.Tensor]  # xy (N,2) -> C (N,3,3)


@dataclass(frozen=True)
class Lamina:
    E1: float  # fibre-direction modulus
    E2: float  # transverse modulus
    G12: float  # in-plane shear modulus
    nu12: float  # major Poisson ratio

    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1  # reciprocity: nu12/E1 = nu21/E2


# Representative unidirectional plies (typical handbook values, units: GPa).
CARBON_EPOXY = Lamina(E1=140.0, E2=10.0, G12=5.0, nu12=0.3)
GLASS_EPOXY = Lamina(E1=39.0, E2=13.0, G12=4.5, nu12=0.28)  # E1/E2 = 3 (mild orthotropy)


def compliance(m: Lamina) -> torch.Tensor:
    """Reduced compliance S (Q = S^-1)."""
    return torch.tensor([
        [1 / m.E1, -m.nu12 / m.E1, 0.0],
        [-m.nu12 / m.E1, 1 / m.E2, 0.0],
        [0.0, 0.0, 1 / m.G12],
    ])


def reduced_stiffness(m: Lamina) -> torch.Tensor:
    """Plane-stress reduced stiffness Q in the material (1, 2) axes."""
    d = 1.0 - m.nu12 * m.nu21
    Q11, Q22, Q12, Q66 = m.E1 / d, m.E2 / d, m.nu12 * m.E2 / d, m.G12
    return torch.tensor([[Q11, Q12, 0.0], [Q12, Q22, 0.0], [0.0, 0.0, Q66]])


def rotate(Q: torch.Tensor, theta_deg: float) -> torch.Tensor:
    """Q-bar for a ply whose fibre axis is at +theta (degrees, CCW) from the global x-axis.

    Standard transformation (e.g. Jones, Mechanics of Composite Materials, eq. 2.85),
    written for engineering shear strain. theta = 0 returns Q unchanged; for theta != 0
    Q-bar16 and Q-bar26 (extension-shear coupling) are non-zero.
    """
    t = math.radians(theta_deg)
    m, n = math.cos(t), math.sin(t)
    Q11, Q12, Q22, Q66 = Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2]
    m2, n2 = m * m, n * n
    Qb11 = Q11 * m2**2 + 2 * (Q12 + 2 * Q66) * m2 * n2 + Q22 * n2**2
    Qb22 = Q11 * n2**2 + 2 * (Q12 + 2 * Q66) * m2 * n2 + Q22 * m2**2
    Qb12 = (Q11 + Q22 - 4 * Q66) * m2 * n2 + Q12 * (m2**2 + n2**2)
    Qb66 = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * m2 * n2 + Q66 * (m2**2 + n2**2)
    Qb16 = (Q11 - Q12 - 2 * Q66) * m**3 * n + (Q12 - Q22 + 2 * Q66) * m * n**3
    Qb26 = (Q11 - Q12 - 2 * Q66) * m * n**3 + (Q12 - Q22 + 2 * Q66) * m**3 * n
    return torch.stack([
        torch.stack([Qb11, Qb12, Qb16]),
        torch.stack([Qb12, Qb22, Qb26]),
        torch.stack([Qb16, Qb26, Qb66]),
    ])


def lamina_stiffness(m: Lamina, theta_deg: float = 0.0) -> torch.Tensor:
    return rotate(reduced_stiffness(m), theta_deg)


def constant_field(C: torch.Tensor) -> StiffnessField:
    """Homogeneous stiffness field (one lamina, no damage)."""
    def field(xy: torch.Tensor) -> torch.Tensor:
        return C.to(xy.dtype).expand(xy.shape[0], 3, 3)
    return field


def lekhnitskii_kt_inf(m: Lamina) -> float:
    """SCF at the edge of a circular hole in an INFINITE orthotropic plate, load along E1.

        K_T_inf = 1 + sqrt( 2 (sqrt(E1/E2) - nu12) + E1/G12 )      (Lekhnitskii 1968)

    Sanity check only: the pass criterion is agreement with FE on the same finite plate.
    """
    return 1.0 + math.sqrt(2.0 * (math.sqrt(m.E1 / m.E2) - m.nu12) + m.E1 / m.G12)
