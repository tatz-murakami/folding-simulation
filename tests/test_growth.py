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
