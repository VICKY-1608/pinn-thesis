"""Choosing the number of damages K by BIC.

    BIC_K = chi2_K + p_K ln N,   p_K = 3K + 1 damage parameters,  N = 40 sensors

chi2_K is the sum of squared data residuals in units of the loss sigma. K = 2 is
chosen only if its extra 3 parameters buy a chi2 drop larger than 3 ln 40 = 11.1.
(The PINN's w network has the same parameters in both fits, so they cancel in
the comparison.) At 0 % noise chi2 is measured against the 0.1 % sigma floor,
so the criterion there is "fits the data better than 0.1 % noise would explain".
"""

from __future__ import annotations

import math


def bic(chi2_sum: float, K: int, n: int) -> float:
    return chi2_sum + (3 * K + 1) * math.log(n)


def select_K(chi2_by_K: dict[int, float], n: int) -> int:
    return min(chi2_by_K, key=lambda K: (bic(chi2_by_K[K], K, n), K))
