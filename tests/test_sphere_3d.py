"""
Smoke tests for the Phase 2 spherical-shell mesh generator.

A single coarse mesh is built once and reused across tests via a session
fixture — Gmsh initialisation dominates the runtime.
"""

import numpy as np
import pytest

from mesh import sphere_3d


R = 1.0
T = 0.2
MESH_SIZE = 0.2


@pytest.fixture(scope="module")
def shell():
    return sphere_3d.generate(R=R, T=T, mesh_size=MESH_SIZE, seed=0)


def test_shapes_and_dtypes(shell):
    nodes, tets, cmask, fixed, en, pp, pn, Tf = shell
    assert nodes.ndim == 2 and nodes.shape[1] == 3 and nodes.dtype == np.float64
    assert tets.ndim == 2 and tets.shape[1] == 4 and tets.dtype == np.int64
    assert cmask.dtype == bool and cmask.shape == (tets.shape[0],)
    assert fixed.dtype == np.int64
    assert en.shape == (tets.shape[0], 3) and en.dtype == np.float64
    assert pp.shape[1] == 3 and pn.shape == pp.shape
    assert Tf.shape == (pp.shape[0],)
    # Connectivity must stay in range
    assert tets.min() >= 0 and tets.max() < nodes.shape[0]


def test_tets_positively_oriented(shell):
    nodes, tets, *_ = shell
    X = nodes[tets]
    det = ((X[:, 1] - X[:, 0]) *
           np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])).sum(axis=1)
    assert (det > 0).all()


def test_inner_outer_radii(shell):
    nodes, *_, pp, _, _ = shell
    r = np.linalg.norm(nodes, axis=1)
    assert r.max() - R < 1e-6
    assert abs(r.min() - R / 2.0) < 1e-6
    # All pial samples sit on the outer surface
    assert np.allclose(np.linalg.norm(pp, axis=1), R, atol=1e-6)


def test_inner_clamp_dofs(shell):
    nodes, _, _, fixed, *_ = shell
    # fixed_dofs must come in groups of 3 (all directions of each inner node)
    assert len(fixed) % 3 == 0
    # Distinct, sorted
    assert (np.diff(fixed) > 0).all()
    # The corresponding nodes sit at r = R/2
    nodes_clamped = fixed[::3] // 3
    r_clamped = np.linalg.norm(nodes[nodes_clamped], axis=1)
    assert np.allclose(r_clamped, R / 2.0, atol=1e-6)


def test_cortex_fraction_plausible(shell):
    _, tets, cmask, *_ = shell
    frac = cmask.sum() / len(tets)
    # Sphere-shell volume ratio (cortex band / full shell) for T/R=0.2 is
    # ~0.49 analytically; mesh discretisation drifts this within ±0.2.
    assert 0.3 < frac < 0.75


def test_elem_normals_outward_unit(shell):
    nodes, tets, cmask, _, en, *_ = shell
    norms = np.linalg.norm(en, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-10)
    centroids = nodes[tets].mean(axis=1)
    r_hat = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    # Sphere normal is exactly the centroid direction
    np.testing.assert_allclose(en[cmask], r_hat[cmask], atol=1e-12)


def test_sigmoid_growth_shape_profile(shell):
    nodes, tets, *_ = shell
    g_shape = sphere_3d.sigmoid_growth_shape(nodes, tets, R=R, T=T)
    centroids = nodes[tets].mean(axis=1)
    y = R - np.linalg.norm(centroids, axis=1)

    # Near the pial (y small) the sigmoid saturates → 1, deep in WM → 0.
    # The shallowest centroid in a coarse mesh sits at y ≈ 0.4 T, so we use
    # 0.5 T as the pial band; the sigmoid is essentially zero past 1.5 T.
    pial_band = y < 0.5 * T
    deep_band = y > 1.5 * T
    assert pial_band.any() and deep_band.any()
    assert g_shape[pial_band].mean() > 0.95
    assert g_shape[deep_band].mean() < 0.05


def test_growth_field_matches_tallinen_eq2(shell):
    """For alpha=1, the assembled per-step field reproduces Eq. 2 exactly."""
    nodes, tets, *_ = shell
    g_shape = sphere_3d.sigmoid_growth_shape(nodes, tets, R=R, T=T)
    alpha = 1.0
    g_field = 1.0 + alpha * g_shape   # Simulation's formula at g_target=1+alpha

    centroids = nodes[tets].mean(axis=1)
    y = R - np.linalg.norm(centroids, axis=1)
    expected = 1.0 + alpha / (1.0 + np.exp(10.0 * (y / T - 1.0)))
    np.testing.assert_allclose(g_field, expected, atol=1e-14)
