"""Check the damage forward model and the baseline before any training."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402

import beam_pinn  # noqa: E402,F401
from beam_damage.baseline import curvature_baseline  # noqa: E402
from beam_damage.cases import CASES_BY_NAME, Q0, Case, Spot  # noqa: E402
from beam_damage.data import as_numpy, loss_sigma, make_measurements  # noqa: E402
from beam_damage.metrics import evaluate, find_detections  # noqa: E402


def test_healthy_deflection_is_textbook():
    # simply supported, uniform load, EI = 1: w(L/2) = 5 q L^4 / 384 = 1 with Q0 = 384/5
    c = CASES_BY_NAME["healthy"]
    assert abs(c.w(np.array([0.5]))[0] - 1.0) < 1e-9
    x = np.linspace(0, 1, 11)
    exact = Q0 / 24 * x * (1 - 2 * x**2 + x**3)  # closed form for E = 1
    assert np.allclose(c.w(x), exact, atol=1e-9)


def test_damaged_forward_solution_satisfies_beam_equation():
    c = CASES_BY_NAME["two"]
    xg, w, _ = c._solve()
    assert abs(w[0]) < 1e-12 and abs(w[-1]) < 1e-12
    h = xg[1] - xg[0]
    # (a) the integrated w has the intended curvature M/E on the fine grid
    w2_fine = (w[2:] - 2 * w[1:-1] + w[:-2]) / h**2
    assert np.abs(w2_fine - c.M(xg[1:-1]) / c.E(xg[1:-1])).max() < 1e-4
    # (b) (E w'')'' = q by nested finite differences. This check has its own O(H^2)
    #     truncation error, largest at the sharp damage: ~0.6 % at H = 5e-4.
    errs = []
    for step in (200, 100):
        ws, xs = w[::step], xg[::step]
        H = h * step
        M = c.E(xs[1:-1]) * (ws[2:] - 2 * ws[1:-1] + ws[:-2]) / H**2
        q = (M[2:] - 2 * M[1:-1] + M[:-2]) / H**2
        errs.append(np.abs(q / Q0 - 1).max())
    assert errs[1] < 1e-2
    assert 3.0 < errs[0] / errs[1] < 5.0  # second-order convergence -> the solution itself is exact


def test_damage_increases_deflection():
    assert CASES_BY_NAME["mid50"].w(np.array([0.5]))[0] > CASES_BY_NAME["mid10"].w(np.array([0.5]))[0] > 1.0


def test_detection_on_exact_profile():
    c = CASES_BY_NAME["two"]
    x = np.linspace(0, 1, 2001)
    m = evaluate(c, x, c.d(x))
    for s in m["spots"]:
        assert s["detected"] and s["loc_err"] < 1e-3
        assert abs(s["sev_err"]) < 1e-6 and abs(s["fwhm_pred"] - s["fwhm"]) < 2e-3
    assert m["n_false"] == 0


def test_no_detection_on_healthy_exact():
    x = np.linspace(0, 1, 501)
    assert find_detections(x, np.zeros_like(x)) == []


def test_baseline_finds_mid_damage_without_noise():
    c = CASES_BY_NAME["mid30"]
    meas = make_measurements(c, 40, 0.0)
    sx, sw = as_numpy(meas)
    b = curvature_baseline(sx, sw, loss_sigma(meas))
    m = evaluate(c, b["x"], b["d"])
    assert m["spots"][0]["detected"] and m["spots"][0]["loc_err"] < 0.03


def test_zero_noise_sigma_floor():
    meas = make_measurements(CASES_BY_NAME["healthy"], 40, 0.0)
    assert meas.sigma == 0.0 and abs(loss_sigma(meas) - 1e-3) < 1e-5
