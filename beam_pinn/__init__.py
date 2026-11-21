"""PINN for identifying E(x) of an Euler-Bernoulli beam from noisy deflections."""

import torch

# 4th-order autograd derivatives lose a lot of precision in float32; float64 on CPU
# is cheap at this problem size and makes L-BFGS behave much better.
torch.set_default_dtype(torch.float64)
