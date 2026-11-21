"""Verify the physics code against the manufactured solution before trusting training."""

import torch

import beam_pinn  # noqa: F401  (sets float64)
from beam_pinn.analytical import E_true, M_true, check_boundary_conditions, q_load, w_true
from beam_pinn.data import make_measurements
from beam_pinn.model import BeamPINN
from beam_pinn.physics import beam_fields, pde_residual


def test_manufactured_solution_satisfies_bcs():
    check_boundary_conditions()


def test_autograd_residual_vanishes_for_exact_fields():
    # If w and E are the exact functions, the autograd residual must be ~0.
    # This checks d_dx, the product-rule-through-autograd, and the sympy load together.
    x = torch.linspace(0, 1, 201).unsqueeze(1)
    r = pde_residual(w_true, E_true, x, q_load)
    assert r.abs().max().item() < 1e-9


def test_moment_matches_analytical():
    x = torch.linspace(0, 1, 101).unsqueeze(1)
    f = beam_fields(w_true, E_true, x)
    assert torch.allclose(f["M"], M_true(x), atol=1e-10)


def test_curvature_never_vanishes_inside():
    # Identifiability: E = M / (I w'') is only defined where w'' != 0.
    x = torch.linspace(0.05, 0.95, 500).unsqueeze(1)
    f = beam_fields(w_true, E_true, x)
    assert (f["w_xx"].abs() > 0.1).all()


def test_model_E_positive_and_shapes():
    m = BeamPINN()
    x = torch.rand(17, 1)
    assert m.w(x).shape == (17, 1)
    assert (m.E(x) > 0).all()


def test_noise_level():
    meas = make_measurements(n_sensors=2000, noise_level=0.02, seed=1)
    est = (meas.w_obs - meas.w_clean).std().item()
    assert abs(est / meas.sigma - 1) < 0.1
