"""Two networks: one for the deflection w(x), one for the stiffness E(x)."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Fully connected tanh network R^in_dim -> R^out_dim (default R -> R, the beam).

    tanh (not ReLU) because we differentiate w four times: ReLU nets have zero
    second derivative almost everywhere, so the beam residual would be meaningless.
    The plate PINN (plate_pinn/) reuses this class with in_dim = 2.
    """

    def __init__(self, width: int = 40, depth: int = 4, in_dim: int = 1, out_dim: int = 1):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BeamPINN(nn.Module):
    def __init__(self, w_width: int = 40, w_depth: int = 4, e_width: int = 20, e_depth: int = 3):
        super().__init__()
        self.w_net = MLP(w_width, w_depth)
        # E(x) is expected to be smoother than w -> a smaller network is an
        # implicit regulariser (fewer ways to put spurious wiggles into E).
        self.e_net = MLP(e_width, e_depth)

    @staticmethod
    def _scale(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x - 1.0  # map [0, 1] -> [-1, 1], the sweet spot for tanh

    def w(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_net(self._scale(x))

    def E(self, x: torch.Tensor) -> torch.Tensor:
        # exp keeps E > 0 (physically required; a negative stiffness would also make
        # the inverse problem admit nonsense solutions). Output layer is
        # zero-biased, so E starts near 1 = the nondimensional reference modulus.
        return torch.exp(self.e_net(self._scale(x)))
