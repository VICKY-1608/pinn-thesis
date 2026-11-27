"""FE reference (scikit-fem P2) checks: patch tests, traction loading, probes, classical SCFs."""

import numpy as np
import pytest

import plate_pinn  # noqa: F401
from plate_pinn.fem import FEReference, mesh_quarter_hole, patch_test, recover, solve_elasticity, solve_hole, tan_fwc
from plate_pinn.material import CARBON_EPOXY, GLASS_EPOXY, lamina_stiffness


def C_hat(m, th=0.0):
    return lamina_stiffness(m, th).numpy() / m.E1


@pytest.mark.parametrize("m,th,R", [(GLASS_EPOXY, 0.0, 0.0), (CARBON_EPOXY, 30.0, 0.0), (GLASS_EPOXY, 30.0, 0.2)])
def test_displacement_patch_test(m, th, R):
    err = patch_test(C_hat(m, th), h=0.1, R=R)
    assert max(err.values()) < 1e-11, err


def test_uniform_tension_quarter_rectangle():
    """Quarter-plate BCs + unit traction on a plate without a hole: sigma = (1, 0, 0), u = S11 x, v = S12 y."""
    C = C_hat(CARBON_EPOXY)
    mesh = mesh_quarter_hole(1.0, 1.0, 0.0, 0.15, 0.15)
    basis, x = solve_elasticity(mesh, C, 1.0, 1.0)
    d = recover(basis, x, C)
    S = np.linalg.inv(C)
    n = mesh.p.shape[1]
    assert np.abs(d["sxx"] - 1).max() < 1e-11
    assert max(np.abs(d["syy"]).max(), np.abs(d["sxy"]).max()) < 1e-11
    assert np.abs(d["u"][:n] - S[0, 0] * mesh.p[0]).max() < 1e-11
    assert np.abs(d["v"][:n] - S[0, 1] * mesh.p[1]).max() < 1e-11


def test_probes_match_nodal_values():
    ref = solve_hole(C_hat(GLASS_EPOXY), 1.0, 1.0, 0.2, 0.2 / 8, 0.15)
    p = ref.mesh.p.T
    vals = ref(p)
    n = p.shape[0]
    for k, v in vals.items():
        assert np.allclose(v, ref.dofs[k][:n], atol=1e-10), k
    # points on the hole edge between nodes and on all outer edges are found
    th = np.linspace(0, np.pi / 2, 50)
    ref(np.stack([0.2 * np.cos(th), 0.2 * np.sin(th)], 1))
    ref(np.array([[1.0, 0.5], [0.5, 1.0], [0.0, 0.5], [0.5, 0.0], [1.0, 1.0]]))


def test_tan_fwc_isotropic_limit():
    # K_T inf = 3 reduces to the Heywood-type isotropic correction 3 (1 - l) / (2 + (1 - l)^3)
    assert tan_fwc(3.0, 0.2) == pytest.approx(3.0 / (3 * 0.8 / (2 + 0.8**3)), rel=1e-12)
    assert tan_fwc(3.0, 0.2) == pytest.approx(3.14, abs=0.01)


def test_kirsch_large_plate():
    iso = np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.0]]) / (1 - 0.09)
    iso[2, 2] = 1 / (2 * 1.3)  # G = E / (2 (1 + nu))
    ref = solve_hole(iso, 5.0, 5.0, 0.2, 0.2 / 32, 0.5)
    assert ref.meta["scf"] == pytest.approx(3.0, rel=0.015)
