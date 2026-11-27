"""Domains, boundary edges with outward normals, and collocation sampling.

Each edge is a map t in [0,1] -> (point, outward unit normal). Random batches draw
t ~ U(0,1) (fresh every Adam step, as in beam_pinn); the fixed L-BFGS set uses evenly
spaced t and a scrambled Sobol sequence for the interior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

EdgeMap = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]  # t (N,1) -> xy (N,2), n (N,2)


@dataclass
class Edge:
    name: str
    length: float
    map: EdgeMap

    def sample(self, n: int, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if gen is None:
            t = ((torch.arange(n) + 0.5) / n).unsqueeze(1)  # midpoints: avoids corner points
        else:
            t = torch.rand(n, 1, generator=gen)
        return self.map(t)


def _segment(name: str, p0: tuple[float, float], p1: tuple[float, float], normal: tuple[float, float]) -> Edge:
    a, b, nrm = torch.tensor(p0), torch.tensor(p1), torch.tensor(normal)
    return Edge(name, float((b - a).norm()), lambda t: (a + t * (b - a), nrm.expand(t.shape[0], 2)))


class Domain:
    bbox: tuple[float, float, float, float]  # x0, x1, y0, y1
    edges: dict[str, Edge]

    def contains(self, xy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def area(self) -> float:
        raise NotImplementedError

    def _box(self, u: torch.Tensor) -> torch.Tensor:
        x0, x1, y0, y1 = self.bbox
        return torch.stack([x0 + (x1 - x0) * u[:, 0], y0 + (y1 - y0) * u[:, 1]], dim=1)

    def sample_interior(self, n: int, gen: torch.Generator | None = None, seed: int = 0) -> torch.Tensor:
        """Uniform interior points (rejection sampling). gen=None -> fixed scrambled Sobol set."""
        out, have = [], 0
        sobol = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed) if gen is None else None
        while have < n:
            m = 2 * (n - have) + 16
            u = sobol.draw(m).to(torch.get_default_dtype()) if sobol is not None else torch.rand(m, 2, generator=gen)
            xy = self._box(u)
            xy = xy[self.contains(xy)]
            out.append(xy)
            have += xy.shape[0]
        return torch.cat(out)[:n]

    def grid(self, n: int = 101) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Regular evaluation grid: returns X, Y (n,n), mask (n,n) and the in-domain points (M,2)."""
        x0, x1, y0, y1 = self.bbox
        X, Y = torch.meshgrid(torch.linspace(x0, x1, n), torch.linspace(y0, y1, n), indexing="xy")
        xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
        mask = self.contains(xy, closed=True).reshape(n, n)
        return X, Y, mask, xy[mask.reshape(-1)]


class Rectangle(Domain):
    def __init__(self, x0: float = 0.0, x1: float = 1.0, y0: float = 0.0, y1: float = 1.0):
        self.bbox = (x0, x1, y0, y1)
        self.edges = {
            "left": _segment("left", (x0, y0), (x0, y1), (-1.0, 0.0)),
            "right": _segment("right", (x1, y0), (x1, y1), (1.0, 0.0)),
            "bottom": _segment("bottom", (x0, y0), (x1, y0), (0.0, -1.0)),
            "top": _segment("top", (x0, y1), (x1, y1), (0.0, 1.0)),
        }

    def contains(self, xy, closed: bool = False):
        x0, x1, y0, y1 = self.bbox
        return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)

    def area(self) -> float:
        x0, x1, y0, y1 = self.bbox
        return (x1 - x0) * (y1 - y0)


class QuarterPlateWithHole(Domain):
    """[0,W] x [0,H] minus the disc r < R centred at the origin (quarter model, symmetry
    planes x = 0 and y = 0). `hole_frac` of the interior points are drawn from the
    annulus R < r < R + hole_band, to resolve the stress concentration: area-uniform for
    hole_grading = 1, r = R + band * u^p (clustered towards the hole edge) for hole_grading = p > 1."""

    def __init__(self, W: float = 1.0, H: float = 1.0, R: float = 0.2, hole_frac: float = 0.0, hole_band: float = 0.2,
                 hole_grading: float = 1.0):
        self.W, self.H, self.R = W, H, R
        self.hole_frac, self.hole_band, self.hole_grading = hole_frac, hole_band, hole_grading
        self.bbox = (0.0, W, 0.0, H)

        def hole_map(t):
            th = t * (math.pi / 2)
            c, s = torch.cos(th), torch.sin(th)
            return torch.cat([R * c, R * s], dim=1), torch.cat([-c, -s], dim=1)  # normal points into the hole

        self.edges = {
            "left": _segment("left", (0.0, R), (0.0, H), (-1.0, 0.0)),  # symmetry: u = 0, t_y = 0
            "bottom": _segment("bottom", (R, 0.0), (W, 0.0), (0.0, -1.0)),  # symmetry: v = 0, t_x = 0
            "right": _segment("right", (W, 0.0), (W, H), (1.0, 0.0)),  # applied traction
            "top": _segment("top", (0.0, H), (W, H), (0.0, 1.0)),  # traction free
            "hole": Edge("hole", math.pi * R / 2, hole_map),  # traction free
        }

    def contains(self, xy, closed: bool = False):
        r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
        inside_box = (xy[:, 0] >= 0) & (xy[:, 0] <= self.W) & (xy[:, 1] >= 0) & (xy[:, 1] <= self.H)
        return inside_box & ((r2 >= self.R**2) if closed else (r2 > self.R**2))

    def area(self) -> float:
        return self.W * self.H - math.pi * self.R**2 / 4

    def sample_interior(self, n: int, gen: torch.Generator | None = None, seed: int = 0) -> torch.Tensor:
        n_ring = int(round(self.hole_frac * n))
        base = super().sample_interior(n - n_ring, gen, seed)
        if n_ring == 0:
            return base
        # Area-uniform points in the quarter annulus R < r < R + band.
        if gen is None:
            u = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed + 1).draw(n_ring).to(base.dtype)
        else:
            u = torch.rand(n_ring, 2, generator=gen)
        R0, R1 = self.R, min(self.R + self.hole_band, self.W, self.H)
        if self.hole_grading == 1.0:
            r = torch.sqrt(R0**2 + u[:, 0] * (R1**2 - R0**2))
        else:
            r = R0 + (R1 - R0) * u[:, 0] ** self.hole_grading
        th = u[:, 1] * (math.pi / 2)
        return torch.cat([base, torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=1)])
