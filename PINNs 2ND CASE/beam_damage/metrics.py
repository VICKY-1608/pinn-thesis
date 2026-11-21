"""Damage detection metrics, applied identically to the PINN and the baseline.

Detection rule (fixed in advance, not tuned on results):
  * a detection is a contiguous region where d_hat(x) > TAU (= 5 % stiffness loss);
  * its location is the peak of d_hat, its severity the peak value, its width the
    full width at half of that peak (FWHM);
  * a detection within MATCH_TOL of a true damage centre is a hit; otherwise it is
    a false alarm. A true damage with no hit is a miss.
"""

from __future__ import annotations

import numpy as np

from .cases import Case

TAU = 0.05
MATCH_TOL = 0.10  # ~3.3 sigma_d
SUPPORT_ZONE = 0.10  # "near a support" = within 0.1 L of x = 0 or x = 1


def _crossing(x, d, i_in, i_out, level):
    """x where d crosses `level` between index i_in (above) and i_out (below)."""
    d_in, d_out = d[i_in], d[i_out]
    t = (d_in - level) / (d_in - d_out) if d_in != d_out else 0.0
    return x[i_in] + t * (x[i_out] - x[i_in])


def find_detections(x: np.ndarray, d: np.ndarray, tau: float = TAU) -> list[dict]:
    above = d > tau
    dets = []
    i = 0
    n = len(x)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and above[j + 1]:
            j += 1
        p = i + int(np.argmax(d[i:j + 1]))
        half = d[p] / 2.0
        lo = p
        while lo > 0 and d[lo - 1] >= half:
            lo -= 1
        hi = p
        while hi < n - 1 and d[hi + 1] >= half:
            hi += 1
        x_lo = _crossing(x, d, lo, lo - 1, half) if lo > 0 else x[0]
        x_hi = _crossing(x, d, hi, hi + 1, half) if hi < n - 1 else x[-1]
        dets.append({
            "x": float(x[p]), "severity": float(d[p]), "fwhm": float(x_hi - x_lo),
            "width_truncated": bool(lo == 0 or hi == n - 1),
            "near_support": bool(min(x[p], 1 - x[p]) < SUPPORT_ZONE),
        })
        i = j + 1
    return dets


def evaluate(case: Case, x: np.ndarray, d_hat: np.ndarray) -> dict:
    dets = find_detections(x, d_hat)
    unmatched = list(range(len(dets)))
    spots = []
    for s in case.spots:
        cands = [k for k in unmatched if abs(dets[k]["x"] - s.center) <= MATCH_TOL]
        rec = {"center": s.center, "severity": s.severity, "fwhm": s.fwhm, "detected": bool(cands)}
        if cands:
            k = min(cands, key=lambda k: abs(dets[k]["x"] - s.center))
            unmatched.remove(k)
            dk = dets[k]
            rec.update(x_pred=dk["x"], loc_err=abs(dk["x"] - s.center), sev_pred=dk["severity"],
                       sev_err=dk["severity"] - s.severity, fwhm_pred=dk["fwhm"],
                       width_truncated=dk["width_truncated"])
        spots.append(rec)
    false = [dets[k] for k in unmatched]

    far = np.ones_like(x, dtype=bool)  # points away from every true damage
    for s in case.spots:
        far &= np.abs(x - s.center) > 3 * s.sigma
    d_true = case.d(x)
    return {
        "spots": spots,
        "false_alarms": false,
        "n_false": len(false),
        "n_false_near_support": sum(f["near_support"] for f in false),
        "max_false_severity": max((f["severity"] for f in false), default=0.0),
        "background_max_abs": float(np.abs(d_hat[far]).max()) if far.any() else float("nan"),
        "d_rmse": float(np.sqrt(np.mean((d_hat - d_true) ** 2))),
        "x_range": [float(x[0]), float(x[-1])],
    }
