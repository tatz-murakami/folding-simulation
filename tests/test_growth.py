"""Tests for the growth kinematics module."""

import numpy as np
import pytest
from folding_simulation.growth import (
    growth_tensor_uniform,
    growth_tensor_uniform_batch,
    surface_normal_2d,
)


def test_identity_at_g_one():
    """g=1 must give F_g = I (no growth)."""
    n = np.array([1.0, 0.0, 0.0])
    F_g = growth_tensor_uniform(1.0, n)
    np.testing.assert_allclose(F_g, np.eye(3), atol=1e-14)


def test_tangential_expansion():
    """F_g (plane_strain=False) should scale both tangential directions by g."""
    n = np.array([0.0, 0.0, 1.0])   # normal = z
    g = 1.3
    F_g = growth_tensor_uniform(g, n, plane_strain=False)

    # Tangential eigenvectors (x, y) should have eigenvalue g
    np.testing.assert_allclose(F_g @ np.array([1.0, 0.0, 0.0]), [g, 0, 0], atol=1e-12)
    np.testing.assert_allclose(F_g @ np.array([0.0, 1.0, 0.0]), [0, g, 0], atol=1e-12)
    # Normal direction (z) unchanged
    np.testing.assert_allclose(F_g @ np.array([0.0, 0.0, 1.0]), [0, 0, 1], atol=1e-12)


def test_tangential_expansion_plane_strain():
    """F_g (plane_strain=True) should scale only in-plane circumferential direction."""
    n = np.array([1.0, 0.0, 0.0])   # normal = x (radial)
    g = 1.3
    F_g = growth_tensor_uniform(g, n, plane_strain=True)

    # Normal (x) unchanged
    np.testing.assert_allclose(F_g @ np.array([1.0, 0.0, 0.0]), [1, 0, 0], atol=1e-12)
    # In-plane tangential (y) grows by g
    np.testing.assert_allclose(F_g @ np.array([0.0, 1.0, 0.0]), [0, g, 0], atol=1e-12)
    # Out-of-plane (z) unchanged — key plane-strain requirement
    np.testing.assert_allclose(F_g @ np.array([0.0, 0.0, 1.0]), [0, 0, 1], atol=1e-12)


def test_determinant():
    """det(F_g) for 3D: g^2 (two tangential directions grow)."""
    n = np.array([0.0, 0.0, 1.0])
    g = 1.4
    F_g = growth_tensor_uniform(g, n, plane_strain=False)
    np.testing.assert_allclose(np.linalg.det(F_g), g**2, rtol=1e-10)


def test_determinant_plane_strain():
    """det(F_g) for plane-strain: g (only one in-plane tangential direction grows)."""
    n = np.array([1.0, 0.0, 0.0])   # normal = x
    g = 1.4
    F_g = growth_tensor_uniform(g, n, plane_strain=True)
    np.testing.assert_allclose(np.linalg.det(F_g), g, rtol=1e-10)


def test_batch_matches_single():
    """Batch version must match single-point version for all inputs."""
    rng = np.random.default_rng(42)
    normals = rng.standard_normal((10, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    g = 1.25

    F_g_batch = growth_tensor_uniform_batch(g, normals)
    for i, n in enumerate(normals):
        F_g_single = growth_tensor_uniform(g, n)
        np.testing.assert_allclose(F_g_batch[i], F_g_single, atol=1e-14)


def test_surface_normal_2d_unit():
    """Surface normal for 2D annulus should be a unit vector."""
    X = np.array([0.8, 0.6, 0.0])
    n = surface_normal_2d(X)
    np.testing.assert_allclose(np.linalg.norm(n), 1.0, atol=1e-12)


def test_surface_normal_2d_radial():
    """Normal should point in the radial direction (outward from z-axis)."""
    X = np.array([3.0, 4.0, 0.5])
    n = surface_normal_2d(X)
    expected = np.array([3.0, 4.0, 0.0]) / 5.0
    np.testing.assert_allclose(n, expected, atol=1e-12)


# ---- growth_factor_field: volumetric (equivolume) growth law --------------

from folding_simulation.growth import growth_factor_field


def _sigma_rho(seed=0, n=500):
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.0, 1.0, n)
    rho = rng.uniform(0.3, 1.2, n)
    return sigma, rho


def test_growth_field_without_density_is_tallinen_eq2():
    """No density shape → bit-identical to 1 + (G − 1)·shape."""
    sigma, _ = _sigma_rho()
    for G in (1.0, 1.3, 2.0):
        np.testing.assert_array_equal(
            growth_factor_field(G, sigma), 1.0 + (G - 1.0) * sigma)


def test_growth_field_unit_density_is_tallinen_eq2():
    """ρ ≡ 1 → Tallinen Eq. 2, 1 + (G − 1)·σ, at every load level."""
    sigma, _ = _sigma_rho()
    ones = np.ones_like(sigma)
    for G in (1.0, 1.2, 1.7, 2.24):
        np.testing.assert_allclose(
            growth_factor_field(G, sigma, ones),
            1.0 + (G - 1.0) * sigma, rtol=0, atol=1e-13)


def test_growth_field_volume_increment_proportional_to_density():
    """Volume-increment check. With F_g = I + (g−1)(I − n⊗n), det F_g = g², so a
    fully-cortical element (σ = 1) adds stress-free volume V_ref·(g² − 1). Under
    the volumetric law that is (G² − 1)·ρ exactly: proportional to ρ at every
    load level, and equal increments in G² give equal volume increments."""
    _, rho = _sigma_rho()
    ones = np.ones_like(rho)
    n = np.array([0.0, 0.0, 1.0])
    for G in (1.1, 1.5, 2.0):
        g = growth_factor_field(G, ones, rho)
        np.testing.assert_allclose(g**2 - 1.0, (G**2 - 1.0) * rho, rtol=1e-12)
        # same statement through the actual growth tensor
        detFg = np.array([np.linalg.det(growth_tensor_uniform(gi, n, plane_strain=False))
                          for gi in g[:20]])
        np.testing.assert_allclose(detFg - 1.0, (G**2 - 1.0) * rho[:20], rtol=1e-10)
    # a rule linear in ρ, g = 1 + (G − 1)·ρ, does NOT have this property
    g_lin = 1.0 + (2.0 - 1.0) * rho
    assert np.abs((g_lin**2 - 1.0) - 3.0 * rho).max() > 1e-2


def test_growth_field_plane_strain_is_linear_in_density():
    """Plane-strain growth has det F_g = g, so added volume ∝ ρ means
    g = 1 + (G − 1)·σ·ρ."""
    sigma, rho = _sigma_rho()
    for G in (1.2, 2.0):
        np.testing.assert_allclose(
            growth_factor_field(G, sigma, rho, plane_strain=True),
            1.0 + (G - 1.0) * sigma * rho, rtol=0, atol=1e-13)


def test_growth_field_small_growth_limit():
    """To first order in (G − 1) the law equals 1 + (G − 1)·σ·ρ."""
    sigma, rho = _sigma_rho()
    eps = 1e-4
    d = growth_factor_field(1 + eps, sigma, rho) - (1.0 + eps * sigma * rho)
    assert np.abs(d).max() < 5 * eps**2
