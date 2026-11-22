"""Identifiability check: chi2 at the truth, and the width profile (sigma fixed, rest fitted)."""
import sys
from pathlib import Path

ROOT = Path(r"D:\VK\Claude Code PINNS")
sys.path[:0] = [str(ROOT / "PINNs 3RD CASE"), str(ROOT / "PINNs 2ND CASE"), str(ROOT)]
import numpy as np
from scipy.optimize import least_squares

import beam_pinn  # noqa
from beam_damage.cases import CASES_BY_NAME
from beam_damage.data import as_numpy, loss_sigma, make_measurements
from param_damage.lsq import forward_w

SIGS = [0.015, 0.02, 0.03, 0.045, 0.06, 0.09, 0.12, 0.15]
for name in ("mid30", "mid50"):
    case = CASES_BY_NAME[name]
    sp = case.spots[0]
    for noise in (0.01, 0.003, 0.0):
        for seed in (0, 1, 2):
            meas = make_measurements(case, 40, noise, seed)
            sx, sw = as_numpy(meas)
            sig = loss_sigma(meas)
            truth = np.array([1.0, sp.center, sp.severity, sp.sigma])
            chi_true = float((((forward_w(truth, 1, sx) - sw) / sig) ** 2).sum())
            prof = []
            for g in SIGS:
                best = None
                for c0 in (0.4, 0.5, 0.6):
                    f = lambda p: (forward_w(np.array([p[0], p[1], p[2], g]), 1, sx) - sw) / sig
                    r = least_squares(f, [1.0, c0, 0.2], bounds=([0.2, 0, 0], [5, 1, 0.95]))
                    if best is None or r.cost < best.cost:
                        best = r
                prof.append((g, 2 * best.cost, best.x[2], best.x[0]))
            chis = np.array([p[1] for p in prof])
            print(f"{name} noise {noise:.1%} seed {seed}: chi2(truth)={chi_true:6.1f}  profile over FWHM "
                  + "  ".join(f"{2.3548 * g:.3f}:{c:5.1f}(s={s:.2f},E0={e:.2f})" for g, c, s, e in prof)
                  + f"   -> range of FWHM within dchi2<4: "
                  + f"{[round(2.3548 * p[0], 3) for p in prof if p[1] - chis.min() < 4]}", flush=True)
