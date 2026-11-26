"""PINN for 2D plane-stress orthotropic elasticity (Phase 2, forward problem).

Reuses beam_pinn's conventions (float64, tanh MLPs, scaled loss terms with
lambda = 1/eps^2 weights, Adam -> L-BFGS). Importing beam_pinn sets float64.
"""

import beam_pinn  # noqa: F401  (sets torch default dtype to float64)

import os

import torch

# CPU threading: on this class of laptop CPU, 8 (hyper)threads are ~2.5x SLOWER than 4 for
# these small float64 networks (measured: 0.36 s vs 0.14 s per step). Override with PINN_THREADS.
torch.set_num_threads(int(os.environ.get("PINN_THREADS", "4")))
