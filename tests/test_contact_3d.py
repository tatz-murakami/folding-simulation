"""
Unit tests for 3D node-face self-contact (Tallinen 2014, p. 12671).

Mini-mesh: two parallel triangles separated by D along +z, plus pair-exclusion
machinery.  Every test exercises a single physical predicate so failures point
to one thing.
"""

import numpy as np
import pytest

from folding_simulation.contact import (
    pial_contact_force_3d,
    precompute_ref_allowed_pairs,
)


@pytest.fixture
def two_plates():
    """6 nodes / 2 triangles, plates at z=0 and z=D in reference."""
    D = 1.0
    nodes = np.array([
        [0., 0., 0.],   # plate-0 v0
        [1., 0., 0.],   # plate-0 v1
        [0., 1., 0.],   # plate-0 v2
        [0., 0., D],    # plate-1 v0
        [1., 0., D],    # plate-1 v1
        [0., 1., D],    # plate-1 v2
    ], dtype=np.float64)
    pial_node_idx = np.arange(6, dtype=np.int64)
    pial_faces    = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    return nodes, pial_node_idx, pial_faces


def test_allowed_pairs_exclude_own_face_vertices(two_plates):
    """Each face's own three vertices must always be excluded, regardless of r_excl."""
    nodes, pial_node_idx, pial_faces = two_plates
    # r_excl=0 → only own-face exclusion kicks in
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.0)
    # Face 0 contains nodes 0,1,2 → those rows must be False at col 0
    assert not allowed[0, 0] and not allowed[1, 0] and not allowed[2, 0]
    # Face 1 contains nodes 3,4,5 → those rows must be False at col 1
    assert not allowed[3, 1] and not allowed[4, 1] and not allowed[5, 1]
    # Cross-pairs should still be allowed
    assert allowed[0, 1] and allowed[3, 0]


def test_allowed_pairs_distance_threshold(two_plates):
    """r_excl larger than plate distance should disallow all cross-pairs."""
    nodes, pial_node_idx, pial_faces = two_plates
    # Plates are 1 apart; their face centroids ~0.33 inside each plate, so
    # plate-to-plate centroid distance ≈ 1.  r_excl > 1.5 → all excluded.
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=1.5)
    assert not allowed.any()


def test_no_contact_when_distance_exceeds_h(two_plates):
    """Plates 1 apart, h=1 → d=h means just at the boundary; no force expected."""
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.1)
    u = np.zeros(3 * 6)
    f = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode='sharp')
    assert np.allclose(f, 0.0)


def test_force_sharp_mode_magnitude(two_plates):
    """Compress plates to d=0.5h. Sharp mode: F_per_pair = 4Ka²(h − d/2) = 3."""
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.1)
    u = np.zeros(3 * 6)
    # Push top plate down by 0.5 → deformed separation = 0.5
    for n in (3, 4, 5):
        u[3*n + 2] = -0.5
    f = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode='sharp')

    # Each plate vertex feels a +z (top) or −z (bottom) force.
    # In this symmetric setup each node participates in two contact pairs
    # (once as contact node, once as a face vertex with bary=1), so the
    # per-node z-force is 2 × F_per_pair = 6.0.
    expected = 6.0
    for n in (3, 4, 5):
        assert np.isclose(f[3*n + 2], +expected), f'top node {n}'
    for n in (0, 1, 2):
        assert np.isclose(f[3*n + 2], -expected), f'bottom node {n}'


def test_force_smooth_mode_magnitude(two_plates):
    """Smooth mode: F_per_pair = 2Ka²(h − d) = 1 at d=0.5h."""
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.1)
    u = np.zeros(3 * 6)
    for n in (3, 4, 5):
        u[3*n + 2] = -0.5
    f = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode='smooth')
    expected = 2.0  # 2 × F_per_pair
    for n in (3, 4, 5):
        assert np.isclose(f[3*n + 2], +expected)
    for n in (0, 1, 2):
        assert np.isclose(f[3*n + 2], -expected)


def test_newtons_third_law(two_plates):
    """Net force across all DOFs must be exactly zero (action = −reaction)."""
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.1)
    u = np.zeros(3 * 6)
    for n in (3, 4, 5):
        u[3*n + 2] = -0.5
    for mode in ('sharp', 'smooth'):
        f = pial_contact_force_3d(
            pial_node_idx, pial_faces, allowed,
            nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode=mode)
        for axis in range(3):
            assert np.isclose(f[axis::3].sum(), 0.0), f'mode={mode}, axis={axis}'


def test_no_force_outside_triangle():
    """Node above the face plane but outside the triangle footprint → no contact."""
    # Single face at z=0; node hovering at (2, 2, 0.3) — above the plane but
    # well outside the triangle (0,0,0)-(1,0,0)-(0,1,0)
    nodes = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        [2., 2., 0.3],
    ], dtype=np.float64)
    pial_node_idx = np.arange(4, dtype=np.int64)
    pial_faces    = np.array([[0, 1, 2]], dtype=np.int64)
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.0)
    f = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, np.zeros(12), mesh_spacing=1.0, K_bulk=1.0, mode='sharp')
    assert np.allclose(f, 0.0)


def test_mode_validation(two_plates):
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(nodes, pial_node_idx, pial_faces, r_excl=0.1)
    with pytest.raises(ValueError, match='Unknown contact mode'):
        pial_contact_force_3d(
            pial_node_idx, pial_faces, allowed,
            nodes, np.zeros(18), mesh_spacing=1.0, K_bulk=1.0, mode='banana')


def _gpu_available():
    try:
        from folding_simulation.kernels_gpu import HAS_GPU
        return HAS_GPU
    except Exception:
        return False


def _run_hash_kernel(nodes, pial_node_idx, pial_faces, allowed, u, h, K, mode):
    """Helper: run the GPU hash kernel pipeline (hash → sort → query)."""
    import cupy as cp
    from folding_simulation.kernels_gpu import (
        cell_hash_kernel, pial_contact_hash_kernel,
    )
    # Grid spans the pial bbox + generous margin
    pial_ref   = nodes[pial_node_idx]
    bbox_lo    = pial_ref.min(axis=0)
    bbox_hi    = pial_ref.max(axis=0)
    span       = bbox_hi - bbox_lo
    margin     = 0.5 * span.max() + 10.0 * h
    origin     = bbox_lo - margin
    extent     = bbox_hi + margin - origin
    n_xyz      = np.maximum(np.ceil(extent / h).astype(np.int64), 1)
    n_cells    = int(n_xyz[0] * n_xyz[1] * n_xyz[2])

    pial_idx_g    = cp.asarray(pial_node_idx.astype(np.int32))
    pial_faces_g  = cp.asarray(pial_faces.astype(np.int32))
    allowed_g     = cp.asarray(allowed)
    nodes_g       = cp.asarray(nodes)
    u_mat_g       = cp.asarray(u.reshape(-1, 3))
    cell_ids_g    = cp.empty(pial_node_idx.shape[0], dtype=cp.int32)
    cell_range_g  = cp.arange(n_cells + 1, dtype=cp.int32)
    f_out_g       = cp.zeros(nodes.size, dtype=cp.float64)

    cell_hash_kernel[(pial_node_idx.shape[0] + 127) // 128, 128](
        pial_idx_g, nodes_g, u_mat_g,
        float(origin[0]), float(origin[1]), float(origin[2]),
        1.0 / h, int(n_xyz[0]), int(n_xyz[1]), int(n_xyz[2]),
        cell_ids_g,
    )
    sort_order   = cp.argsort(cell_ids_g)
    sorted_ids   = cell_ids_g[sort_order]
    cell_starts  = cp.searchsorted(sorted_ids, cell_range_g).astype(cp.int32)
    pial_contact_hash_kernel[(pial_faces.shape[0] + 127) // 128, 128](
        pial_idx_g, pial_faces_g, allowed_g,
        sort_order, cell_starts,
        nodes_g, u_mat_g,
        float(origin[0]), float(origin[1]), float(origin[2]),
        1.0 / h, int(n_xyz[0]), int(n_xyz[1]), int(n_xyz[2]),
        h, K * h * h, 0 if mode == 'sharp' else 1, f_out_g,
    )
    return cp.asnumpy(f_out_g)


@pytest.mark.skipif(not _gpu_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('mode', ['sharp', 'smooth'])
def test_hash_kernel_matches_brute(two_plates, mode):
    """Spatial-hash kernel must match the brute-force kernel byte-for-byte."""
    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(
        nodes, pial_node_idx, pial_faces, r_excl=0.1)
    u = np.zeros(3 * 6)
    for n in (3, 4, 5):
        u[3*n + 2] = -0.5

    f_cpu = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode=mode)
    f_hash = _run_hash_kernel(
        nodes, pial_node_idx, pial_faces, allowed,
        u, h=1.0, K=1.0, mode=mode)
    np.testing.assert_allclose(f_hash, f_cpu, atol=1e-12)


@pytest.mark.skipif(not _gpu_available(), reason='CUDA unavailable')
def test_hash_kernel_multi_cell_traversal():
    """Two plates positioned so the face bbox straddles multiple grid cells.

    Verifies the hash kernel correctly walks a multi-cell bbox: the bottom
    plate is large (edge ~10 × h) so its bbox spans ~10 grid cells along
    each axis while the top plate sits in just a couple of them.
    """
    h = 0.1
    nodes = np.array([
        # Large bottom triangle: edge ~1
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        # Small upper triangle sitting 0.5·h above the bottom one's centroid
        [0.30, 0.30, 0.5 * h],
        [0.40, 0.30, 0.5 * h],
        [0.30, 0.40, 0.5 * h],
    ], dtype=np.float64)
    pial_node_idx = np.arange(6, dtype=np.int64)
    pial_faces    = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    allowed = precompute_ref_allowed_pairs(
        nodes, pial_node_idx, pial_faces, r_excl=0.05)
    u = np.zeros(3 * 6)

    f_cpu = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=h, K_bulk=1.0, mode='sharp')
    f_hash = _run_hash_kernel(
        nodes, pial_node_idx, pial_faces, allowed,
        u, h=h, K=1.0, mode='sharp')
    np.testing.assert_allclose(f_hash, f_cpu, atol=1e-12)


@pytest.mark.skipif(not _gpu_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('mode', ['sharp', 'smooth'])
def test_gpu_kernel_matches_cpu(two_plates, mode):
    """CUDA contact kernel must match the scipy CPU implementation to ULP."""
    import numpy as np
    import cupy as cp
    from folding_simulation.kernels_gpu import pial_contact_kernel

    nodes, pial_node_idx, pial_faces = two_plates
    allowed = precompute_ref_allowed_pairs(
        nodes, pial_node_idx, pial_faces, r_excl=0.1)

    u = np.zeros(3 * 6)
    for n in (3, 4, 5):
        u[3*n + 2] = -0.5      # compress plates to d=0.5h

    # CPU reference
    f_cpu = pial_contact_force_3d(
        pial_node_idx, pial_faces, allowed,
        nodes, u, mesh_spacing=1.0, K_bulk=1.0, mode=mode)

    # GPU kernel
    pial_idx_g    = cp.asarray(pial_node_idx.astype(np.int32))
    pial_faces_g  = cp.asarray(pial_faces.astype(np.int32))
    allowed_g     = cp.asarray(allowed)
    nodes_g       = cp.asarray(nodes)
    u_mat_g       = cp.asarray(u.reshape(-1, 3))
    f_gpu_buf     = cp.zeros(3 * 6, dtype=cp.float64)
    mode_int      = 0 if mode == 'sharp' else 1

    threads = (16, 16)
    blocks  = (
        (pial_faces.shape[0]    + threads[0] - 1) // threads[0],
        (pial_node_idx.shape[0] + threads[1] - 1) // threads[1],
    )
    pial_contact_kernel[blocks, threads](
        pial_idx_g, pial_faces_g, allowed_g,
        nodes_g, u_mat_g, 1.0, 1.0, mode_int, f_gpu_buf,
    )
    f_gpu = cp.asnumpy(f_gpu_buf)

    np.testing.assert_allclose(f_gpu, f_cpu, atol=1e-12)


def test_legacy_mode_names_translated_in_simulation():
    """Old checkpoints used 'paper'/'smoothed'. Simulation.__init__ must
    silently coerce these to the new 'sharp'/'smooth' spellings."""
    import numpy as np
    from folding_simulation.solver import Simulation
    # Minimal 2D CST inputs — just enough to construct a Simulation.
    nodes = np.array([[0., 0.], [1., 0.], [0., 1.]])
    elements = np.array([[0, 1, 2]])
    cortex_mask = np.array([True])
    mu_field = np.array([1.0])
    lam_field = np.array([1.0])
    fixed_dofs = np.array([], dtype=np.int64)

    sim_old = Simulation(nodes, elements, cortex_mask, mu_field, lam_field,
                         fixed_dofs, contact_mode='paper')
    assert sim_old.contact_mode == 'sharp'

    sim_old2 = Simulation(nodes, elements, cortex_mask, mu_field, lam_field,
                          fixed_dofs, contact_mode='smoothed')
    assert sim_old2.contact_mode == 'smooth'

    # New names pass through unchanged.
    sim_new = Simulation(nodes, elements, cortex_mask, mu_field, lam_field,
                         fixed_dofs, contact_mode='sharp')
    assert sim_new.contact_mode == 'sharp'
