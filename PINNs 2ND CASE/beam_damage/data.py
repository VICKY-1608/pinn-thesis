"""Noisy sensor data for a damage case, in Step 1's Measurements container."""

from __future__ import annotations

import numpy as np
import torch

from beam_pinn.data import Measurements

from .cases import Case

SIGMA_FLOOR_REL = 1e-3  # loss-scaling sigma used when the true noise is 0 (see README)


def make_measurements(case: Case, n_sensors: int = 40, noise_level: float = 0.01, seed: int = 0) -> Measurements:
    """Same sensor layout and noise model as Step 1 (noise relative to max|w|)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.linspace(0.02, 0.98, n_sensors).unsqueeze(1)
    w_clean = torch.as_tensor(case.w(x.numpy()))
    sigma = noise_level * w_clean.abs().max().item()
    w_obs = w_clean + sigma * torch.randn(w_clean.shape, generator=gen, dtype=w_clean.dtype)
    return Measurements(x=x, w_obs=w_obs, w_clean=w_clean, sigma=sigma)


def loss_sigma(meas: Measurements) -> float:
    """sigma used to scale the data term: the true noise std, floored.

    The data term is divided by sigma^2. With 0 % noise that is a division by zero,
    and Step 1 showed that even a tiny sigma (0.01 %) makes the loss so stiff that
    training does not converge in the budget. So the scaling sigma is floored at
    0.1 % of max|w|. The data themselves are not changed.
    """
    return max(meas.sigma, SIGMA_FLOOR_REL * meas.w_obs.abs().max().item())


def as_numpy(meas: Measurements) -> tuple[np.ndarray, np.ndarray]:
    return meas.x.squeeze(1).numpy(), meas.w_obs.squeeze(1).numpy()
