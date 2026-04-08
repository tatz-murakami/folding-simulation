"""
FEM assembly for nonlinear elasticity with growth.

Element type: linear tetrahedra (T4).
2D plane-strain is handled as a thin 3D slab with all z-DOFs constrained.

For each element:
    F   = I + grad(u)      total deformation gradient (constant per linear tet)
    F_e = F @ inv(F_g)     elastic part

Performance design
------------------
- Shape function gradients (dN) and volumes are constant (reference mesh never
  changes). They are precomputed once by precompute_mesh_data() and reused.
- F_g_inv is also precomputed once per growth step (g_field changes between
  steps but not between Newton iterations within a step).
- min_jacobian() is fully vectorized — no Python loop.
- K_e assembly uses a single einsum instead of a 4x4 Python loop.
- The remaining Python loop over elements in assemble() is the dominant cost.
  See SPEEDUP NOTE below for the Numba path.

SPEEDUP NOTE
------------
The element loop in assemble() is the bottleneck (~2s per call for ~8k elements).
The next step is to JIT-compile it with Numba. The element kernel
(element_residual_stiffness) is written to be Numba-compatible (no Python objects).
To activate Numba: pip install numba, then apply @numba.njit to the kernel
and the loop. This gives ~20-50x speedup.

Indexing: dof(node a, direction i) = 3*a + i
"""

import numpy as np
from scipy.sparse import coo_matrix
from .material import pk1_stress, material_tangent
from .growth import growth_tensor_uniform
from . import kernels as _kernels   # triggers Numba JIT warmup at import


# ---------------------------------------------------------------------------
# Precomputed mesh data (constant across all Newton iterations)
# ---------------------------------------------------------------------------

def precompute_mesh_data(
    nodes: np.ndarray,
    elements: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute shape function gradients and normals for all elements.

    These quantities depend only on the reference mesh (nodes), which never
    changes. Call once and reuse across all Newton iterations and load steps.

    Parameters
    ----------
    nodes    : (n_nodes, 3) reference coordinates
    elements : (n_elems, 4) connectivity

    Returns
    -------
    dN_all   : (n_elems, 4, 3)  shape function gradients dN_a/dX_j
    vols     : (n_elems,)       element volumes
    normals  : (n_elems, 3)     outward radial normal at element centroid
    """
    n_elems = elements.shape[0]
    X_all = nodes[elements]                          # (n_elems, 4, 3)

    # Edge vectors from node 0
    e1 = X_all[:, 1] - X_all[:, 0]                  # (n_elems, 3)
    e2 = X_all[:, 2] - X_all[:, 0]
    e3 = X_all[:, 3] - X_all[:, 0]

    # Jacobian matrix per element: (n_elems, 3, 3) with edges as columns
    J = np.stack([e1, e2, e3], axis=2)
    detJ = np.linalg.det(J)                          # (n_elems,)
    vols = np.abs(detJ) / 6.0                        # (n_elems,)

    J_inv = np.linalg.inv(J)                         # (n_elems, 3, 3)

    # Shape gradients for nodes 1,2,3:
    #   dN_a/dX_i = J_inv[e, a, i]  (a=0,1,2 maps to nodes 1,2,3)
    # Derivation: N_{a+1}(X) = xi_{a+1}(X), so dN_{a+1}/dX_i = d xi_{a+1}/dX_i = J_inv[a, i].
    # The einsum 'eij,aj->eai' incorrectly gave J_inv[e, i, a] (transposed).
    dN_global = J_inv                                        # (n_elems, 3, 3)
    dN0 = -dN_global.sum(axis=1, keepdims=True)             # (n_elems, 1, 3)
    dN_all = np.concatenate([dN0, dN_global], axis=1)       # (n_elems, 4, 3)

    # Outward surface normal at centroid (radial direction for annulus)
    centroids = X_all.mean(axis=1)                   # (n_elems, 3)
    r_vec = centroids.copy()
    r_vec[:, 2] = 0.0                                # project to x-y plane
    r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
    r_norm = np.where(r_norm < 1e-14, 1.0, r_norm)
    normals = r_vec / r_norm                         # (n_elems, 3)

    return dN_all, vols, normals


def precompute_growth_inv(
    g_field: np.ndarray,
    normals: np.ndarray,
    plane_strain: bool = True,
) -> np.ndarray:
    """
    Precompute inv(F_g) for all elements at the current growth state.

    Call once per load step (when g_field changes).

    Parameters
    ----------
    g_field      : (n_elems,) growth factor per element
    normals      : (n_elems, 3) surface normals (from precompute_mesh_data)
    plane_strain : if True, exclude z from growth (required for 2D slab)

    Returns
    -------
    F_g_inv_all : (n_elems, 3, 3)
    """
    from .growth import growth_tensor_uniform_batch
    F_g_all = growth_tensor_uniform_batch(g_field, normals, plane_strain=plane_strain)
    F_g_inv_all = np.linalg.inv(F_g_all)
    return F_g_inv_all


# ---------------------------------------------------------------------------
# Element residual and stiffness (single element, Python/NumPy)
# ---------------------------------------------------------------------------

def element_residual_stiffness(
    X_e: np.ndarray,
    u_e: np.ndarray,
    g: float,
    mu: float,
    lam: float,
    dN: np.ndarray | None = None,
    vol: float | None = None,
    F_g_inv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Element internal force and stiffness for one tetrahedron.

    Parameters
    ----------
    X_e    : (4, 3) reference coordinates
    u_e    : (4, 3) nodal displacements
    g      : growth factor
    mu     : shear modulus
    lam    : first Lame parameter
    dN     : (4, 3) precomputed shape gradients (computed if None)
    vol    : precomputed volume (computed if None)
    F_g_inv: (3, 3) precomputed inv(F_g) (computed if None)

    Returns
    -------
    R_e : (12,)    element residual
    K_e : (12, 12) element stiffness
    """
    if dN is None or vol is None:
        dN, vol = _tet_shape_grad(X_e)

    F = np.eye(3) + u_e.T @ dN

    if F_g_inv is None:
        X_c = X_e.mean(axis=0)
        r = np.array([X_c[0], X_c[1], 0.0])
        norm = np.linalg.norm(r)
        n = r / norm if norm > 1e-14 else np.array([1.0, 0.0, 0.0])
        F_g_inv = np.linalg.inv(growth_tensor_uniform(g, n, plane_strain=True))

    F_e = F @ F_g_inv

    P = pk1_stress(F_e, mu, lam)
    A = material_tangent(F_e, mu, lam)

    P_F = P @ F_g_inv.T
    A_F = np.einsum('imkn,jm,ln->ijkl', A, F_g_inv, F_g_inv)

    R_e = (P_F @ dN.T).T * vol          # (4, 3)

    # Vectorised K_e: one einsum instead of a 4x4 Python loop
    # K_e[a,i,b,j] = A_F[i,j,k,l] * dN[a,j] * dN[b,l] * vol  -> reshape to (12,12)
    K_e = np.einsum('ijkl,aj,bl->iakb', A_F, dN, dN) * vol
    K_e = K_e.reshape(12, 12)

    return R_e.flatten(), K_e


def _tet_shape_grad(X_e: np.ndarray) -> tuple[np.ndarray, float]:
    """Single-element shape gradient (fallback when precomputed data unavailable)."""
    e1 = X_e[1] - X_e[0]
    e2 = X_e[2] - X_e[0]
    e3 = X_e[3] - X_e[0]
    J = np.stack([e1, e2, e3], axis=1)
    detJ = np.linalg.det(J)
    vol = abs(detJ) / 6.0
    if abs(detJ) < 1e-14:
        raise ValueError("Degenerate element: near-zero volume.")
    J_inv = np.linalg.inv(J)
    dN_global = np.eye(3) @ J_inv
    dN0 = -dN_global.sum(axis=0)
    return np.vstack([dN0, dN_global]), vol


# ---------------------------------------------------------------------------
# Minimum Jacobian — fully vectorised, no Python loop
# ---------------------------------------------------------------------------

def min_jacobian(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    g_field: np.ndarray,
    dN_all: np.ndarray | None = None,
    F_g_inv_all: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> float:
    """
    Minimum det(F_e) over all elements — Numba JIT compiled.

    Parameters
    ----------
    nodes       : (n_nodes, 3)
    elements    : (n_elems, 4)
    u           : (n_dof,)
    g_field     : (n_elems,)
    dN_all      : (n_elems, 4, 3) precomputed (computed if None)
    F_g_inv_all : (n_elems, 3, 3) precomputed (computed if None)
    normals     : (n_elems, 3) precomputed (needed if F_g_inv_all is None)

    Returns
    -------
    min_J : float
    """
    if dN_all is None:
        dN_all, _, normals = precompute_mesh_data(nodes, elements)
    if F_g_inv_all is None:
        F_g_inv_all = precompute_growth_inv(g_field, normals)

    u_mat = np.ascontiguousarray(u.reshape(-1, 3))
    elems_i32 = np.ascontiguousarray(elements, dtype=np.int32)
    return float(_kernels.min_jacobian_loop(elems_i32, u_mat, dN_all, F_g_inv_all))


# ---------------------------------------------------------------------------
# Global assembly — sparse COO format
# ---------------------------------------------------------------------------

def assemble(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    g_field: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    dN_all: np.ndarray | None = None,
    vols: np.ndarray | None = None,
    F_g_inv_all: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, object]:
    """
    Assemble global residual and sparse stiffness matrix.

    Pass precomputed dN_all, vols, F_g_inv_all for maximum performance.

    Parameters
    ----------
    nodes, elements, u, g_field, mu_field, lam_field : as before
    dN_all      : (n_elems, 4, 3)  precomputed shape gradients
    vols        : (n_elems,)       precomputed volumes
    F_g_inv_all : (n_elems, 3, 3)  precomputed inv(F_g)
    normals     : (n_elems, 3)     precomputed normals

    Returns
    -------
    R : (n_dof,)   global residual
    K : CSR sparse global stiffness matrix
    """
    n_nodes = nodes.shape[0]
    n_dof = n_nodes * 3
    n_elems = elements.shape[0]
    dof_per_elem = 12

    if dN_all is None or vols is None or normals is None:
        dN_all, vols, normals = precompute_mesh_data(nodes, elements)
    if F_g_inv_all is None:
        F_g_inv_all = precompute_growth_inv(g_field, normals)

    R = np.zeros(n_dof)
    n_entries = n_elems * dof_per_elem * dof_per_elem
    rows = np.empty(n_entries, dtype=np.int32)
    cols = np.empty(n_entries, dtype=np.int32)
    vals = np.empty(n_entries)

    # Per-element output arrays for parallel scatter
    R_all    = np.zeros((n_elems, dof_per_elem))
    dofs_all = np.zeros((n_elems, dof_per_elem), dtype=np.int32)
    ok_all   = np.ones(n_elems, dtype=np.bool_)

    # Ensure contiguous C-order arrays for Numba
    u_mat      = np.ascontiguousarray(u.reshape(n_nodes, 3))
    elems_i32  = np.ascontiguousarray(elements, dtype=np.int32)
    dN_c       = np.ascontiguousarray(dN_all)
    Fginv_c    = np.ascontiguousarray(F_g_inv_all)
    vols_c     = np.ascontiguousarray(vols)
    mu_c       = np.ascontiguousarray(mu_field)
    lam_c      = np.ascontiguousarray(lam_field)
    g_c        = np.ascontiguousarray(g_field)

    _kernels.assemble_loop(
        nodes, elems_i32, u_mat,
        g_c, mu_c, lam_c,
        dN_c, vols_c, Fginv_c,
        rows, cols, vals, R_all, dofs_all, ok_all,
    )
    if not ok_all.all():
        raise ValueError("Element inversion detected during assembly (det(F_e) <= 0).")

    # Scatter per-element residuals into global R (safe after parallel loop)
    np.add.at(R, dofs_all.ravel(), R_all.ravel())

    K = coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return R, K
