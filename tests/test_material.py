"""Tests for the Neo-Hookean material model."""

import numpy as np
import pytest
from folding_simulation.material import pk1_stress, material_tangent, lame_parameters


MU = 1.0
NU = 0.45
_, LAM = lame_parameters(MU, NU)


def test_zero_stress_at_identity():
    """P = 0 when F_e = I (stress-free reference configuration)."""
    F_e = np.eye(3)
    P = pk1_stress(F_e, MU, LAM)
    np.testing.assert_allclose(P, 0.0, atol=1e-12)


def test_pk1_symmetry_under_rigid_rotation():
    """Cauchy stress (sigma = P F^T / J) must be symmetric for any F."""
    rng = np.random.default_rng(0)
    F_e = np.eye(3) + 0.1 * rng.standard_normal((3, 3))
    J = np.linalg.det(F_e)
    P = pk1_stress(F_e, MU, LAM)
    sigma = P @ F_e.T / J
    np.testing.assert_allclose(sigma, sigma.T, atol=1e-10)


def test_tangent_consistency_with_finite_difference():
    """
    Check A[i,j,k,l] = dP[i,j]/dF[k,l] numerically via finite differences.
    """
    rng = np.random.default_rng(1)
    F_e = np.eye(3) + 0.15 * rng.standard_normal((3, 3))
    A = material_tangent(F_e, MU, LAM)

    eps = 1e-6
    A_fd = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            dF = np.zeros((3, 3))
            dF[k, l] = eps
            P_plus  = pk1_stress(F_e + dF, MU, LAM)
            P_minus = pk1_stress(F_e - dF, MU, LAM)
            A_fd[:, :, k, l] = (P_plus - P_minus) / (2 * eps)

    np.testing.assert_allclose(A, A_fd, rtol=1e-4, atol=1e-8)


def test_positive_strain_energy():
    """Strain energy W > 0 for any F_e != I (physically required)."""
    # W = mu/2*(I1-3) - mu*lnJ + lam/2*lnJ^2
    F_e = np.diag([1.2, 0.9, 1.1])
    J = np.linalg.det(F_e)
    I1 = np.trace(F_e.T @ F_e)
    lnJ = np.log(J)
    W = MU / 2 * (I1 - 3) - MU * lnJ + LAM / 2 * lnJ**2
    assert W > 0, f"Strain energy should be positive, got {W}"


def test_lame_parameters():
    """Lame parameters satisfy lam = 2*mu*nu/(1-2*nu)."""
    mu, lam = lame_parameters(2.0, 0.3)
    assert mu == pytest.approx(2.0)
    expected_lam = 2.0 * 2.0 * 0.3 / (1.0 - 2.0 * 0.3)
    assert lam == pytest.approx(expected_lam)
