"""Checks for the parametric damage model before any long training."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "PINNs 2ND CASE"), str(HERE.parent)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import beam_pinn  # noqa: E402,F401
from beam_damage.cases import CASES_BY_NAME, Q0, Case  # noqa: E402
from beam_damage.data import as_numpy, loss_sigma, make_measurements  # noqa: E402
from beam_damage.metrics import evaluate  # noqa: E402
from param_damage.cases import STEP30  # noqa: E402
from param_damage.lsq import fit_lsq, forward_w  # noqa: E402
from param_damage.model import S_MAX, SIG_MAX, SIG_MIN, ParamE, ParamPINN, gaussian_d  # noqa: E402
from param_damage.scan import scan_init  # noqa: E402
from param_damage.select import bic, select_K  # noqa: E402


def test_param_E_matches_true_gaussian_case():
    c = CASES_BY_NAME["two"]
    e = ParamE(2)
    e.set_physical(1.0, [0.3, 0.7], [0.3, 0.2], [0.03, 0.03])
    x = np.linspace(0, 1, 501)
    with torch.no_grad():
        E = e(torch.as_tensor(x).unsqueeze(1)).squeeze(1).numpy()
    assert np.abs(E - c.E(x)).max() < 1e-6
    p = e.physical()
    assert abs(p["fwhm"][0] - c.spots[0].fwhm) < 1e-6


def test_constraints_hold_for_any_raw_values():
    e = ParamE(2)
    with torch.no_grad():
        for prm in e.parameters():
            prm.copy_(torch.randn_like(prm) * 50)
    assert e.E0().item() > 0
    assert (e.c() >= 0).all() and (e.c() <= 1).all()
    assert (e.s() >= 0).all() and (e.s() <= S_MAX).all()
    assert (e.sig() >= SIG_MIN).all() and (e.sig() <= SIG_MAX).all()
    x = torch.linspace(0, 1, 101).unsqueeze(1)
    e.set_physical(1.0, [0.5, 0.5], [0.9, 0.9], [0.05, 0.05])  # two severe damages on top of each other
    assert (e(x) > 0).all()  # product form keeps E > 0


def test_param_pinn_has_step1_interface_and_grad_reaches_damage_params():
    from beam_damage.cases import q_load
    from beam_pinn.losses import LossWeights, Scales, loss_terms, total_loss

    m = ParamPINN(1)
    meas = make_measurements(CASES_BY_NAME["mid30"], 40, 0.01, 0)
    sc = Scales.from_problem(meas, q_load)
    t = loss_terms(m, meas, torch.rand(64, 1), q_load, sc)
    total_loss(t, LossWeights(reg=0.0), ("data", "pde", "bc")).backward()
    for prm in (m.e.a0, m.e.a_c, m.e.a_s, m.e.a_sig):
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and prm.grad.abs().sum() > 0


def test_lsq_forward_model_matches_step2_reference():
    for name in ("healthy", "mid50", "two"):
        c = CASES_BY_NAME[name]
        K = len(c.spots)
        p = np.array([1.0] + [s.center for s in c.spots] + [s.severity for s in c.spots]
                     + [s.sigma for s in c.spots])
        x = np.linspace(0.02, 0.98, 40)
        if K == 0:
            p = np.array([1.0, 0.5, 0.0, 0.05])
            K = 1
        assert np.abs(forward_w(p, K, x) - c.w(x)).max() < 1e-6


def test_step_case_shape_and_solution():
    x = np.linspace(0, 1, 20001)
    d = STEP30.d(x)
    assert abs(d.max() - 0.30) < 1e-3
    m = evaluate(STEP30, x, d)
    s = m["spots"][0]
    assert s["detected"] and abs(s["fwhm_pred"] - 0.10) < 1e-3 and m["n_false"] == 0
    # forward solution: w'' = M / E
    xg, w, _ = STEP30._solve()
    h = xg[1] - xg[0]
    w2 = (w[2:] - 2 * w[1:-1] + w[:-2]) / h**2
    assert np.abs(w2 - Case.M(xg[1:-1]) / STEP30.E(xg[1:-1])).max() < 1e-4
    assert abs(w[0]) < 1e-12 and abs(w[-1]) < 1e-12
    assert STEP30.w(np.array([0.5]))[0] > 1.0


def test_lsq_recovers_noise_free_gaussian_damage():
    c = CASES_BY_NAME["mid30"]
    meas = make_measurements(c, 40, 0.0, 0)
    sx, sw = as_numpy(meas)
    f = fit_lsq(sx, sw, loss_sigma(meas), 1)
    assert abs(f["c"][0] - 0.5) < 5e-3 and abs(f["s"][0] - 0.3) < 0.02 and abs(f["sigma"][0] - 0.03) < 3e-3
    assert abs(f["E0"] - 1.0) < 0.01


def test_bic_prefers_two_damages_only_when_needed():
    n = 40
    assert select_K({1: 40.0, 2: 35.0}, n) == 1  # 5 < 3 ln 40 = 11.1
    assert select_K({1: 60.0, 2: 38.0}, n) == 2
    assert abs((bic(0, 2, n) - bic(0, 1, n)) - 3 * math.log(40)) < 1e-12
    c = CASES_BY_NAME["two"]
    meas = make_measurements(c, 40, 0.003, 0)
    sx, sw = as_numpy(meas)
    sig = loss_sigma(meas)
    l1 = fit_lsq(sx, sw, sig, 1)
    l2 = fit_lsq(sx, sw, sig, 2, prev=np.array(l1["p"]))
    assert select_K({1: l1["chi2_sum"], 2: l2["chi2_sum"]}, n) == 2
    assert sorted(round(x, 1) for x in l2["c"]) == [0.3, 0.7]


def test_scan_finds_damage_from_exact_curvature():
    """With the true w (no network), the scan must put the damage near the truth."""
    c = CASES_BY_NAME["mid30"]
    xg, wg, kg = c._solve()

    def w_fn(x):  # differentiable cubic-free stand-in: true w via its known curvature
        raise NotImplementedError

    # Feed the scan an exact curvature by monkeypatching warmup_curvature.
    import param_damage.scan as sc
    orig = sc.warmup_curvature
    sc.warmup_curvature = lambda _w, x: np.interp(x, xg, kg)
    try:
        r1 = scan_init(w_fn, 1)
        r2 = scan_init(w_fn, 2)
    finally:
        sc.warmup_curvature = orig
    assert abs(r1["c"][0] - 0.5) <= 0.02 and abs(r1["E0"] - 1.0) < 0.05
    assert min(abs(x - 0.5) for x in r2["c"]) <= 0.02
    d1 = gaussian_d(np.array([0.5]), r1["c"], r1["s"], r1["sigma"])[0]
    assert 0.2 <= d1 <= 0.4


def test_q0_unchanged():
    assert Q0 == 384.0 / 5.0
