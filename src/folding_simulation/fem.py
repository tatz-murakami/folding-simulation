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
- assemble() and min_jacobian() use Numba parallel element loops (prange).
  Each element's 3x3 kernel fits in L1 cache — this is faster than batch
  NumPy einsum which materializes large (n_elems,3,3,3,3) intermediates.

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
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute shape function gradients and normals for all elements.

    These quantities depend only on the reference mesh (nodes), which never
    changes. Call once and reuse across all Newton iterations and load steps.

    Parameters
    ----------
    nodes    : (n_nodes, 3) reference coordinates
    elements : (n_elems, 4) connectivity
    normals  : (n_elems, 3) optional — outward unit normals per element.
               If provided, used directly (correct for non-circular geometry).
               If None, falls back to radial-from-origin (valid for annulus only).

    Returns
    -------
    dN_all   : (n_elems, 4, 3)  shape function gradients dN_a/dX_j
    vols     : (n_elems,)       element volumes
    normals  : (n_elems, 3)     outward unit normal per element
    """
    X_all = nodes[elements]                          # (n_elems, 4, 3)

    # Edge vectors from node 0
    e1 = X_all[:, 1] - X_all[:, 0]
    e2 = X_all[:, 2] - X_all[:, 0]
    e3 = X_all[:, 3] - X_all[:, 0]

    J = np.stack([e1, e2, e3], axis=2)
    detJ = np.linalg.det(J)
    vols = np.abs(detJ) / 6.0

    J_inv = np.linalg.inv(J)
    dN_global = J_inv                                        # (n_elems, 3, 3)
    dN0 = -dN_global.sum(axis=1, keepdims=True)             # (n_elems, 1, 3)
    dN_all = np.concatenate([dN0, dN_global], axis=1)       # (n_elems, 4, 3)

    if normals is None:
        # Fallback: radial direction from origin (correct for circular annulus only)
        centroids = X_all.mean(axis=1)
        r_vec = centroids.copy(); r_vec[:, 2] = 0.0
        r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
        r_norm = np.where(r_norm < 1e-14, 1.0, r_norm)
        normals = r_vec / r_norm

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
    Minimum det(F_e) over all elements — fully vectorized.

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
# CST (2D triangle) precompute and residual assembly
# ---------------------------------------------------------------------------

def precompute_mesh_data_cst(
    nodes_2d: np.ndarray,
    elements: np.ndarray,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute shape function gradients and areas for CST elements.

    Analogous to precompute_mesh_data for tetrahedra.

    Parameters
    ----------
    nodes_2d : (n_nodes, 2) 2D reference coordinates
    elements : (n_elems, 3) triangle connectivity
    normals  : (n_elems, 3) optional 3D outward normals per element.
               If None, defaults to [0, 1, 0] (upward — correct for rect domain).

    Returns
    -------
    dN_all  : (n_elems, 3, 2)  shape function gradients dN_a/dX_j
    areas   : (n_elems,)       element areas
    normals : (n_elems, 3)     outward unit normals (3D, for growth tensor)
    """
    X_all = nodes_2d[elements]                       # (n_elems, 3, 2)
    e1 = X_all[:, 1] - X_all[:, 0]                  # (n_elems, 2)
    e2 = X_all[:, 2] - X_all[:, 0]                  # (n_elems, 2)

    # 2D Jacobian: J[e] = [[e1x, e1y], [e2x, e2y]]
    J = np.stack([e1, e2], axis=1)                   # (n_elems, 2, 2)
    detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    areas = np.abs(detJ) / 2.0

    J_inv = np.linalg.inv(J)                         # (n_elems, 2, 2)
    # dN for nodes 1,2: J_inv rows; dN for node 0: negated sum
    dN_12 = J_inv                                    # (n_elems, 2, 2)
    dN_0  = -dN_12.sum(axis=1, keepdims=True)        # (n_elems, 1, 2)
    dN_all = np.concatenate([dN_0, dN_12], axis=1)  # (n_elems, 3, 2)

    if normals is None:
        normals = np.zeros((len(elements), 3))
        normals[:, 1] = 1.0   # upward = [0,1,0] for rect domain

    return dN_all, areas, normals


def assemble_residual_cst(
    nodes_2d: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    dN_all: np.ndarray,
    areas: np.ndarray,
    F_g_inv_all: np.ndarray,
    _buffers: dict | None = None,
) -> np.ndarray:
    """
    Assemble global residual for CST elements (2 DOFs per node).

    Parameters
    ----------
    nodes_2d    : (n_nodes, 2)
    elements    : (n_elems, 3)
    u           : (2*n_nodes,)    flattened displacement
    mu_field    : (n_elems,)
    lam_field   : (n_elems,)
    dN_all      : (n_elems, 3, 2) precomputed shape gradients
    areas       : (n_elems,)      precomputed areas
    F_g_inv_all : (n_elems, 3, 3) precomputed inv(F_g)
    _buffers    : optional dict with pre-allocated arrays {'R_all', 'ok_all',
                  'dofs_all', 'R_global'} to avoid per-call allocation overhead.
                  Created by make_cst_buffers(). If None, arrays are allocated here.

    Returns
    -------
    R : (2*n_nodes,) global residual
    """
    n_nodes  = nodes_2d.shape[0]
    n_elems  = elements.shape[0]

    if _buffers is not None:
        R_all    = _buffers['R_all']
        dofs_all = _buffers['dofs_all']
        ok_all   = _buffers['ok_all']
        R        = _buffers['R_global']
        R[:] = 0.0
        ok_all[:] = True
    else:
        R_all    = np.zeros((n_elems, 6))
        dofs_all = _kernels.precompute_dofs_cst(
            np.ascontiguousarray(elements, dtype=np.int32), n_nodes)
        ok_all   = np.ones(n_elems, dtype=np.bool_)
        R        = np.zeros(2 * n_nodes)

    u_mat    = u.reshape(n_nodes, 2)

    _kernels.residual_cst_fast(
        np.ascontiguousarray(elements, dtype=np.int32),
        np.ascontiguousarray(u_mat),
        np.ascontiguousarray(mu_field),
        np.ascontiguousarray(lam_field),
        np.ascontiguousarray(dN_all),
        np.ascontiguousarray(areas),
        np.ascontiguousarray(F_g_inv_all),
        R_all, dofs_all, ok_all,
    )
    if not ok_all.all():
        raise ValueError("Element inversion detected in CST residual assembly.")

    _kernels.scatter_cst(R_all, dofs_all, R)
    return R


def compute_strain_energy_cst(
    nodes_2d: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    dN_all: np.ndarray,
    areas: np.ndarray,
    F_g_inv_all: np.ndarray,
) -> float:
    """
    Total elastic strain energy for the CST mesh at displacement u.

    Used by domain width optimization to find the energy-minimising aspect ratio.

    Parameters
    ----------
    nodes_2d    : (n_nodes, 2)
    elements    : (n_elems, 3)
    u           : (2*n_nodes,) flattened displacement
    mu_field    : (n_elems,)
    lam_field   : (n_elems,)
    dN_all      : (n_elems, 3, 2) shape function gradients
    areas       : (n_elems,)      element areas
    F_g_inv_all : (n_elems, 3, 3) inverse growth tensors

    Returns
    -------
    E : float  total strain energy
    """
    u_mat = np.ascontiguousarray(u.reshape(nodes_2d.shape[0], 2))
    return float(_kernels.energy_loop_cst(
        np.ascontiguousarray(elements, dtype=np.int32),
        u_mat,
        np.ascontiguousarray(mu_field),
        np.ascontiguousarray(lam_field),
        np.ascontiguousarray(dN_all),
        np.ascontiguousarray(areas),
        np.ascontiguousarray(F_g_inv_all),
    ))


def make_cst_buffers(
    n_elems: int,
    n_nodes: int,
    elements: np.ndarray,
    mu_field: np.ndarray | None = None,
    lam_field: np.ndarray | None = None,
    dN_all: np.ndarray | None = None,
    areas: np.ndarray | None = None,
) -> dict:
    """
    Pre-allocate reusable buffers for assemble_residual_cst / the explicit DR loop.

    Pass mu_field, lam_field, dN_all, areas to also pre-convert static arrays to
    contiguous float64 — avoids 7 ascontiguousarray calls per DR iteration.
    """
    elems_i32 = np.ascontiguousarray(elements, dtype=np.int32)
    bufs = {
        'R_all':    np.zeros((n_elems, 6)),
        'dofs_all': _kernels.precompute_dofs_cst(elems_i32, n_nodes),
        'ok_all':   np.ones(n_elems, dtype=np.bool_),
        'R_global': np.zeros(2 * n_nodes),
        'elements': elems_i32,
    }
    if mu_field  is not None: bufs['mu']   = np.ascontiguousarray(mu_field)
    if lam_field is not None: bufs['lam']  = np.ascontiguousarray(lam_field)
    if dN_all    is not None: bufs['dN']   = np.ascontiguousarray(dN_all)
    if areas     is not None: bufs['areas']= np.ascontiguousarray(areas)
    return bufs


# ---------------------------------------------------------------------------
# Residual-only assembly — for explicit solver (no stiffness matrix)
# ---------------------------------------------------------------------------

def assemble_residual(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    dN_all: np.ndarray | None = None,
    vols: np.ndarray | None = None,
    F_g_inv_all: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> np.ndarray:
    """
    Assemble global residual vector only (no stiffness matrix).

    ~3–4× cheaper per call than assemble() because the element tangent A
    is never computed. Used by the explicit dynamic relaxation solver.

    Parameters
    ----------
    nodes, elements, u, mu_field, lam_field : as in assemble()
    dN_all      : (n_elems, 4, 3)  precomputed shape gradients
    vols        : (n_elems,)       precomputed volumes
    F_g_inv_all : (n_elems, 3, 3)  precomputed inv(F_g)
    normals     : (n_elems, 3)     precomputed normals (used only when recomputing
                                   F_g_inv_all from scratch — rarely needed)

    Returns
    -------
    R : (n_dof,) global residual
    """
    n_nodes = nodes.shape[0]
    n_dof = n_nodes * 3
    n_elems = elements.shape[0]
    dof_per_elem = 12

    if dN_all is None or vols is None or normals is None:
        dN_all, vols, normals = precompute_mesh_data(nodes, elements)
    if F_g_inv_all is None:
        raise ValueError("F_g_inv_all must be provided (precomputed per load step).")

    R_all    = np.zeros((n_elems, dof_per_elem))
    dofs_all = np.zeros((n_elems, dof_per_elem), dtype=np.int32)
    ok_all   = np.ones(n_elems, dtype=np.bool_)

    u_mat     = np.ascontiguousarray(u.reshape(n_nodes, 3))
    elems_i32 = np.ascontiguousarray(elements, dtype=np.int32)
    dN_c      = np.ascontiguousarray(dN_all)
    Fginv_c   = np.ascontiguousarray(F_g_inv_all)
    vols_c    = np.ascontiguousarray(vols)
    mu_c      = np.ascontiguousarray(mu_field)
    lam_c     = np.ascontiguousarray(lam_field)

    _kernels.residual_only_loop(
        elems_i32, u_mat,
        mu_c, lam_c,
        dN_c, vols_c, Fginv_c,
        R_all, dofs_all, ok_all,
    )
    if not ok_all.all():
        raise ValueError("Element inversion detected during residual assembly.")

    R = np.zeros(n_dof)
    np.add.at(R, dofs_all.ravel(), R_all.ravel())
    return R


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

    # Scatter per-element residuals into global R
    np.add.at(R, dofs_all.ravel(), R_all.ravel())

    K = coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return R, K
