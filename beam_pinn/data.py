"""Synthetic noisy displacement measurements (the 'experiment')."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .analytical import w_true


@dataclass
class Measurements:
    x: torch.Tensor  # (N, 1) sensor positions
    w_obs: torch.Tensor  # (N, 1) noisy deflections
    w_clean: torch.Tensor  # (N, 1) noise-free deflections (for diagnostics only)
    sigma: float  # noise standard deviation (absolute)


def make_measurements(n_sensors: int = 40, noise_level: float = 0.01, seed: int = 0) -> Measurements:
    """Sample w(x) at evenly spaced interior sensors and add Gaussian noise.

    noise_level is relative to max|w|, e.g. 0.01 -> 1 % of peak deflection.
    Sensors avoid the exact supports (you would not glue a sensor on the pin).
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.linspace(0.02, 0.98, n_sensors).unsqueeze(1)
    w_clean = w_true(x)
    sigma = noise_level * w_clean.abs().max().item()
    w_obs = w_clean + sigma * torch.randn(w_clean.shape, generator=gen, dtype=w_clean.dtype)
    return Measurements(x=x, w_obs=w_obs, w_clean=w_clean, sigma=sigma)
