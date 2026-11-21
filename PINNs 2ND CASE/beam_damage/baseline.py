"""Classic curvature-based damage identification (the baseline to beat).

1. Smooth the noisy deflections with a quintic smoothing spline. The smoothing
   level uses the discrepancy principle: residual sum of squares ~= N sigma^2,
   i.e. fit the data to the noise level and no further. The known supports
   w(0) = w(1) = 0 are added as heavily weighted points (the PINN gets them too).
2. Evaluate the smoothed curve at the sensor positions and take the central
   finite-difference curvature  w''_i = (w_{i+1} - 2 w_i + w_{i-1}) / h^2.
3. The moment is known (statically determinate beam), so E_i = M(x_i) / (I w''_i)
   and d_i = 1 - E_i / E0.

Same information as the PINN: known load, known BCs, known noise sigma, known E0.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import UnivariateSpline

from .cases import E0, I_SECTION, Case


def curvature_baseline(x: np.ndarray, w_obs: np.ndarray, sigma: float) -> dict[str, np.ndarray]:
    xa = np.concatenate([[0.0], x, [1.0]])
    wa = np.concatenate([[0.0], w_obs, [0.0]])
    weights = np.concatenate([[100.0 / sigma], np.full_like(x, 1.0 / sigma), [100.0 / sigma]])
    spline = UnivariateSpline(xa, wa, w=weights, k=5, s=len(x))  # sum((w_i r_i)^2) <= N
    w_s = spline(x)
    h = x[1] - x[0]
    w_xx = (w_s[2:] - 2 * w_s[1:-1] + w_s[:-2]) / h**2
    xi = x[1:-1]
    E = Case.M(xi) / (I_SECTION * w_xx)
    return {"x": xi, "w_smooth": w_s, "w_xx": w_xx, "E": E, "d": 1.0 - E / E0}
