"""Verify the plate physics code before trusting any training run.

The central check: plug the EXACT manufactured fields into the same residual code used
for training; every residual (equilibrium, constitutive, displacement BC, traction BC)
must vanish to round-off, for both formulations and for an off-axis ply.
"""

import math

import pytest
import torch

import plate_pinn  # noqa: F401  (float64)
from plate_pinn.losses import TERMS, LossWeights, loss_terms, sample_batch, scaled_residuals
from plate_pinn.material import (CARBON_EPOXY, GLASS_EPOXY, compliance, constant_field, lamina_stiffness,
                                 lekhnitskii_kt_inf, reduced_stiffness, rotate)
from plate_pinn.model import PlatePINN
from plate_pinn.physics import interior_residuals
from plate_pinn.problems import hole_problem, mms_problem
from plate_pinn.train import lra_targets, ntk_targets


# ---- material ---------------------------------------------------------------------
@pytest.mark.parametrize("lam", [CARBON_EPOXY, GLASS_EPOXY])
def test_Q_is_inverse_compliance_and_spd(lam):
    Q = reduced_stiffness(lam)
    assert torch.allclose(Q, Q.T)
    assert torch.allclose(Q @ compliance(lam), torch.eye(3), atol=1e-12)
    assert (torch.linalg.eigvalsh(Q) > 0).all()


def _T_matrices(theta_deg):
    """Stress and (engineering) strain transformation global -> material axes."""
    t = math.radians(theta_deg)
    m, n = math.cos(t), math.sin(t)
    T_s = torch.tensor([[m * m, n * n, 2 * m * n], [n * n, m * m, -2 * m * n], [-m * n, m * n, m * m - n * n]])
    T_e = torch.tensor([[m * m, n * n, m * n], [n * n, m * m, -m * n], [-2 * m * n, 2 * m * n, m * m - n * n]])
    return T_s, T_e


@pytest.mark.parametrize("theta", [0.0, 15.0, 30.0, 45.0, 60.0, 90.0, -30.0])
def test_rotated_stiffness_matches_tensor_transformation(theta):
    # Q-bar = T_s^-1 Q T_e, an independent route to the closed-form rotation.
    Q = reduced_stiffness(CARBON_EPOXY)
    T_s, T_e = _T_matrices(theta)
    ref = torch.linalg.solve(T_s, Q @ T_e)
    assert torch.allclose(rotate(Q, theta), ref, rtol=1e-12, atol=1e-10)


def test_rotation_special_cases():
    Q = reduced_stiffness(CARBON_EPOXY)
    assert torch.allclose(rotate(Q, 0.0), Q)
    Q90 = rotate(Q, 90.0)
    assert math.isclose(Q90[0, 0].item(), Q[1, 1].item(), rel_tol=1e-12)
    assert math.isclose(Q90[1, 1].item(), Q[0, 0].item(), rel_tol=1e-12)
    assert abs(rotate(Q, 30.0)[0, 2].item()) > 1.0  # extension-shear coupling appears off-axis


def test_lekhnitskii_isotropic_limit():
    from plate_pinn.material import Lamina
    E, nu = 1.0, 0.3
    assert math.isclose(lekhnitskii_kt_inf(Lamina(E, E, E / (2 * (1 + nu)), nu)), 3.0, rel_tol=1e-12)


# ---- manufactured solution: residuals of the exact fields vanish ---------------------
@pytest.mark.parametrize("form", ["mixed", "displacement"])
@pytest.mark.parametrize("theta", [0.0, 30.0])
def test_exact_fields_have_zero_residual(form, theta):
    prob = mms_problem(CARBON_EPOXY, theta)
    gen = torch.Generator().manual_seed(0)
    batch = sample_batch(prob, 500, 200, gen)
    res = scaled_residuals(prob.exact, prob, batch, form)
    assert set(res) == set(TERMS[form])
    for k, r in res.items():
        assert r.abs().max().item() < 1e-10, (k, r.abs().max().item())


def test_residual_detects_wrong_field():
    # Guard against a vacuous test: perturb u and the residuals must become O(1e-3) or more.
    prob = mms_problem()

    def wrong(xy):
        f = prob.exact(xy)
        f["u"] = f["u"] + 0.01 * torch.sin(3 * xy[:, 0:1]) * xy[:, 1:2]
        return f

    batch = sample_batch(prob, 500, 200, torch.Generator().manual_seed(0))
    for form in ("mixed", "displacement"):
        terms = loss_terms(scaled_residuals(wrong, prob, batch, form))
        assert terms["eq" if form == "displacement" else "const"].item() > 1e-6


def test_mms_body_force_is_nontrivial_and_scales_are_positive():
    prob = mms_problem()
    xy = torch.rand(100, 2)
    assert prob.body(xy).abs().max().item() > 0.1
    assert all(v > 0 for v in prob.scales.values())


# ---- non-dimensionalisation -------------------------------------------------------
def test_scaled_equations_match_physical_equations():
    """Map a (deliberately non-exact) hatted field to physical units with arbitrary
    L, sigma0, E_ref; the physical equilibrium residual must equal b_ref x hatted residual."""
    from plate_pinn.scaling import Scaling
    prob = mms_problem()
    sc = Scaling(L=0.25, sigma0=3.0e2, E_ref=CARBON_EPOXY.E1 * 1e3)
    C_hat = lamina_stiffness(CARBON_EPOXY) / CARBON_EPOXY.E1
    C_phys = C_hat * sc.E_ref

    def hat_field(xyh):
        f = prob.exact(xyh)
        f["u"] = f["u"] + 0.05 * torch.cos(2 * xyh[:, 1:2])
        f["sxy"] = f["sxy"] * 1.1
        return f

    def phys_field(xy):
        f = hat_field(xy / sc.L)
        return {k: v * (sc.u_ref if k in ("u", "v") else sc.sigma0) for k, v in f.items()}

    xyh = torch.rand(200, 2)
    for form in ("mixed", "displacement"):
        r_hat = interior_residuals(hat_field, xyh, constant_field(C_hat), prob.body, form)
        r_phys = interior_residuals(phys_field, xyh * sc.L, constant_field(C_phys),
                                    lambda xy: prob.body(xy / sc.L) * sc.b_ref, form)
        assert torch.allclose(r_phys["eq"], r_hat["eq"] * sc.b_ref, rtol=1e-9, atol=1e-9)
        if form == "mixed":
            assert torch.allclose(r_phys["const"], r_hat["const"] * sc.sigma0, rtol=1e-9, atol=1e-9)


# ---- model, geometry, weighting --------------------------------------------------------
@pytest.mark.parametrize("form", ["mixed", "displacement"])
def test_model_outputs(form):
    prob = mms_problem()
    m = PlatePINN(form, prob.domain.bbox, prob.scales, width=8, depth=2)
    out = m(torch.rand(13, 2))
    assert set(out) == ({"u", "v", "sxx", "syy", "sxy"} if form == "mixed" else {"u", "v"})
    assert all(v.shape == (13, 1) for v in out.values())


def test_hole_geometry_and_bcs():
    prob = hole_problem(GLASS_EPOXY, hole_frac=0.3)
    dom = prob.domain
    xy = dom.sample_interior(3000, torch.Generator().manual_seed(1))
    assert xy.shape == (3000, 2) and dom.contains(xy).all()
    xh, nh = dom.edges["hole"].sample(50)
    assert torch.allclose(xh.norm(dim=1), torch.full((50,), 0.2))
    assert torch.allclose((xh * nh).sum(1), torch.full((50,), -0.2))  # normal points into the hole
    assert {bc.edge.name: bc.kind for bc in prob.bcs} == {
        "left": ("u", "t"), "bottom": ("t", "u"), "right": ("t", "t"), "top": ("t", "t"), "hole": ("t", "t")}


@pytest.mark.parametrize("form", ["mixed", "displacement"])
def test_adaptive_weight_targets_are_finite(form):
    prob = mms_problem()
    m = PlatePINN(form, prob.domain.bbox, prob.scales, width=8, depth=2)
    batch = sample_batch(prob, 64, 32, torch.Generator().manual_seed(0))
    res = scaled_residuals(m, prob, batch, form)
    terms = loss_terms(res)
    for tgt in (lra_targets(m, terms), ntk_targets(m, res, 4, torch.Generator().manual_seed(0))):
        assert set(tgt) == set(TERMS[form])
        assert all(math.isfinite(v) and v > 0 for v in tgt.values())
        assert tgt["eq"] == 1.0
    assert LossWeights().as_dict(form).keys() == tgt.keys()


def test_boundary_groups_equal_weight_and_mms_unchanged():
    """bc terms = mean over (edge, component) groups of the group mean; identity on the MMS square."""
    from plate_pinn.losses import _equal_group_weight

    a, b = torch.full((10,), 2.0), torch.full((40,), 1.0)
    assert _equal_group_weight([a, b]).pow(2).mean().item() == pytest.approx((4.0 + 1.0) / 2)
    gen = torch.Generator().manual_seed(0)
    for n_bc in (400, 800):
        batch = sample_batch(mms_problem(CARBON_EPOXY), 50, n_bc, gen)
        sizes = {e[1].shape[0] for e in batch.edges}
        assert len(sizes) == 1  # equal groups -> weights are exactly 1 (MMS results unaffected)


def test_hard_bc_quarter_hole_exact_and_smooth():
    """Every BC of the hole problem is satisfied exactly by the output transform, for any weights."""
    from plate_pinn.model import QuarterHoleHardBC

    prob = hole_problem(GLASS_EPOXY, 0.0, hole_frac=0.3)
    torch.manual_seed(3)
    m = PlatePINN("mixed", prob.domain.bbox, prob.scales, 20, 3, hard_bc=QuarterHoleHardBC(1.0, 1.0, 0.2))
    batch = sample_batch(prob, 200, 400, torch.Generator().manual_seed(0))
    t = loss_terms(scaled_residuals(m, prob, batch, "mixed"))
    assert t["bc_u"].item() < 1e-28 and t["bc_t"].item() < 1e-28
    assert torch.isfinite(t["eq"]) and t["eq"].item() > 0


def test_fourier_features_and_hole_grading():
    from plate_pinn.model import FourierFeatures

    ff = FourierFeatures(8, 2.0, seed=0)
    assert ff(torch.zeros(5, 2)).shape == (5, 18)
    flat = hole_problem(GLASS_EPOXY, 0.0, hole_frac=0.5).domain.sample_interior(4000, torch.Generator().manual_seed(0))
    graded = hole_problem(GLASS_EPOXY, 0.0, hole_frac=0.5, hole_grading=2.0).domain.sample_interior(
        4000, torch.Generator().manual_seed(0))
    near = lambda xy: (xy.norm(dim=1) < 0.25).float().mean().item()  # noqa: E731
    assert near(graded) > near(flat)
    assert (graded.norm(dim=1) > 0.2).all()


def test_rar_pool_grows():
    from plate_pinn.train import TrainConfig, train

    prob = hole_problem(GLASS_EPOXY, 0.0, hole_frac=0.3)
    m = PlatePINN("mixed", prob.domain.bbox, prob.scales, 10, 2)
    cfg = TrainConfig(adam_steps=21, lbfgs_steps=0, n_interior=64, n_boundary=80, rar_every=10, rar_add=7,
                      rar_candidates=300, log_every=100)
    h = train(m, prob, cfg, verbose=False)
    assert h.rar_points == 14


def test_lbfgs_chunks_resample_and_rar():
    from plate_pinn.train import TrainConfig, train

    prob = hole_problem(GLASS_EPOXY, 0.0, hole_frac=0.3)
    m = PlatePINN("mixed", prob.domain.bbox, prob.scales, 10, 2)
    cfg = TrainConfig(adam_steps=11, lbfgs_steps=6, lbfgs_chunk=3, n_interior=64, n_boundary=80,
                      n_interior_lbfgs=64, n_boundary_lbfgs=80, rar_every=10, rar_add=5, rar_candidates=200,
                      log_every=1000)
    h = train(m, prob, cfg, verbose=False)
    assert h.rar_points == 10  # 1 update in Adam + 1 before the second L-BFGS chunk
