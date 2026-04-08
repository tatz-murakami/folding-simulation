"""
Numba-JIT compiled kernels for FEM assembly.

All functions in this module are compiled to native machine code on first call
(cached to disk thereafter). They contain no Python objects — only NumPy arrays
and scalars — which is required for Numba nopython mode.

Design choices
--------------
- Inline 3x3 determinant and inverse: avoids repeated np.linalg.* call overhead
  inside the element loop and gives the compiler more optimization opportunity.
- No np.einsum: Numba does not support einsum in nopython mode. All contractions
  are written as explicit nested loops — the JIT compiler optimises these well.
- parallel=True with prange: elements are independent → embarrassingly parallel.
  - K: each element writes to its own pre-allocated COO slice → no race condition.
  - R: each element's contribution (R_e, dofs) is stored in R_all/dofs_all arrays
    (one row per element) and scattered into the global R after the parallel loop
    using np.add.at — avoids write races on shared DOFs.
  - ok_all[e]: per-element inversion flag; checked after the loop.
"""

import numpy as np
import numba as nb


# ---------------------------------------------------------------------------
# 3x3 primitives — inline for speed
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _det3(A):
    return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
          - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
          + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))


@nb.njit(cache=True)
def _inv3(A):
    """Closed-form inverse of a 3x3 matrix (cofactor / determinant)."""
    d = _det3(A)
    B = np.empty((3, 3))
    B[0, 0] =  (A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1]) / d
    B[1, 0] = -(A[1, 0]*A[2, 2] - A[1, 2]*A[2, 0]) / d
    B[2, 0] =  (A[1, 0]*A[2, 1] - A[1, 1]*A[2, 0]) / d
    B[0, 1] = -(A[0, 1]*A[2, 2] - A[0, 2]*A[2, 1]) / d
    B[1, 1] =  (A[0, 0]*A[2, 2] - A[0, 2]*A[2, 0]) / d
    B[2, 1] = -(A[0, 0]*A[2, 1] - A[0, 1]*A[2, 0]) / d
    B[0, 2] =  (A[0, 1]*A[1, 2] - A[0, 2]*A[1, 1]) / d
    B[1, 2] = -(A[0, 0]*A[1, 2] - A[0, 2]*A[1, 0]) / d
    B[2, 2] =  (A[0, 0]*A[1, 1] - A[0, 1]*A[1, 0]) / d
    return B


@nb.njit(cache=True)
def _matmul3(A, B):
    """3x3 matrix multiply."""
    C = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C[i, j] += A[i, k] * B[k, j]
    return C


# ---------------------------------------------------------------------------
# Neo-Hookean stress and tangent — Numba-compatible (no einsum)
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _pk1_and_tangent(F_e, mu, lam):
    """
    Compute first Piola-Kirchhoff stress P and material tangent A simultaneously.

    P[i,j]      = mu*(F_e[i,j] - F_inv_T[i,j]) + lam*lnJ*F_inv_T[i,j]
    A[i,j,k,l]  = mu*delta_ik*delta_jl
                + (mu - lam*lnJ) * F_inv[j,k] * F_inv[l,i]
                + lam * F_inv_T[i,j] * F_inv_T[k,l]

    Returns
    -------
    P   : (3, 3)
    A   : (3, 3, 3, 3)
    ok  : bool  — False if J <= 0 (element inverted)
    """
    J = _det3(F_e)
    ok = J > 0.0
    if not ok:
        return np.zeros((3, 3)), np.zeros((3, 3, 3, 3)), ok

    lnJ = np.log(J)
    F_inv = _inv3(F_e)

    # F_inv_T[i,j] = F_inv[j,i]
    P = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            F_invT_ij = F_inv[j, i]
            P[i, j] = mu * (F_e[i, j] - F_invT_ij) + lam * lnJ * F_invT_ij

    coeff2 = mu - lam * lnJ
    A = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    # Term 1: mu * delta_ik * delta_jl
                    t1 = mu if (i == k and j == l) else 0.0
                    # Term 2: (mu - lam*lnJ) * F_inv[j,k] * F_inv[l,i]
                    t2 = coeff2 * F_inv[j, k] * F_inv[l, i]
                    # Term 3: lam * F_invT[i,j] * F_invT[k,l]
                    #       = lam * F_inv[j,i] * F_inv[l,k]
                    t3 = lam * F_inv[j, i] * F_inv[l, k]
                    A[i, j, k, l] = t1 + t2 + t3

    return P, A, ok


# ---------------------------------------------------------------------------
# Element kernel — one tetrahedron
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _element_kernel(u_e, F_g_inv, dN, vol, mu, lam):
    """
    Compute element residual R_e (12,) and stiffness K_e (12,12).

    Parameters
    ----------
    u_e     : (4, 3) nodal displacements
    F_g_inv : (3, 3) precomputed inv(F_g) for this element
    dN      : (4, 3) precomputed shape function gradients
    vol     : float  element volume
    mu, lam : material parameters

    Returns
    -------
    R_e  : (12,)
    K_e  : (12, 12)
    ok   : bool  — False if element inverted
    """
    # Total deformation gradient F[i,j] = delta_ij + sum_a u_e[a,i] * dN[a,j]
    F = np.zeros((3, 3))
    for i in range(3):
        F[i, i] = 1.0
    for a in range(4):
        for i in range(3):
            for j in range(3):
                F[i, j] += u_e[a, i] * dN[a, j]

    # Elastic deformation gradient F_e = F @ F_g_inv
    F_e = _matmul3(F, F_g_inv)

    P, A, ok = _pk1_and_tangent(F_e, mu, lam)
    if not ok:
        return np.zeros(12), np.zeros((12, 12)), False

    # Pull-back: P_F[i,j] = sum_m P[i,m] * F_g_inv[j,m]  (= P @ F_g_inv.T)
    P_F = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for m in range(3):
                P_F[i, j] += P[i, m] * F_g_inv[j, m]

    # Pull-back tangent: A_F[i,j,k,l] = sum_{m,n} A[i,m,k,n]*F_g_inv[j,m]*F_g_inv[l,n]
    A_F = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    s = 0.0
                    for m in range(3):
                        for n in range(3):
                            s += A[i, m, k, n] * F_g_inv[j, m] * F_g_inv[l, n]
                    A_F[i, j, k, l] = s

    # Element residual R_e[a,i] = sum_j P_F[i,j] * dN[a,j] * vol
    R_e = np.zeros(12)
    for a in range(4):
        for i in range(3):
            s = 0.0
            for j in range(3):
                s += P_F[i, j] * dN[a, j]
            R_e[3*a + i] = s * vol

    # Element stiffness K_e[3a+i, 3b+k] = sum_{j,l} A_F[i,j,k,l]*dN[a,j]*dN[b,l]*vol
    K_e = np.zeros((12, 12))
    for a in range(4):
        for b in range(4):
            for i in range(3):
                for k in range(3):
                    s = 0.0
                    for j in range(3):
                        for l in range(3):
                            s += A_F[i, j, k, l] * dN[a, j] * dN[b, l]
                    K_e[3*a + i, 3*b + k] = s * vol

    return R_e, K_e, True


# ---------------------------------------------------------------------------
# Assembly loop — parallel over elements
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def assemble_loop(
    nodes, elements, u_mat,
    g_field, mu_field, lam_field,
    dN_all, vols, F_g_inv_all,
    rows, cols, vals, R_all, dofs_all, ok_all,
):
    """
    Parallel assembly loop over all elements.

    Each element is independent: K COO entries go to a pre-allocated slice
    (no race), and R contributions are stored in R_all/dofs_all for scatter
    after the loop (avoids write races on shared DOFs).

    Parameters
    ----------
    nodes        : (n_nodes, 3)
    elements     : (n_elems, 4)
    u_mat        : (n_nodes, 3)  u reshaped
    g_field      : (n_elems,)
    mu_field     : (n_elems,)
    lam_field    : (n_elems,)
    dN_all       : (n_elems, 4, 3)
    vols         : (n_elems,)
    F_g_inv_all  : (n_elems, 3, 3)
    rows, cols   : (n_elems * 144,) int32 — pre-allocated COO indices
    vals         : (n_elems * 144,) float64 — pre-allocated COO values
    R_all        : (n_elems, 12)  float64 — per-element residual (output)
    dofs_all     : (n_elems, 12)  int32   — per-element DOF indices (output)
    ok_all       : (n_elems,)     bool    — per-element inversion flag (output)
    """
    n_elems = elements.shape[0]
    dpe = 12

    for e in nb.prange(n_elems):
        # Gather nodal displacements
        u_e = np.empty((4, 3))
        for a in range(4):
            nd = elements[e, a]
            for i in range(3):
                u_e[a, i] = u_mat[nd, i]

        R_e, K_e, ok = _element_kernel(
            u_e, F_g_inv_all[e], dN_all[e], vols[e], mu_field[e], lam_field[e]
        )
        ok_all[e] = ok

        # Build DOF indices for this element
        for a in range(4):
            nd = elements[e, a]
            for i in range(3):
                dofs_all[e, 3*a + i] = 3*nd + i

        # Store R_e for scatter after the parallel loop
        for ai in range(dpe):
            R_all[e, ai] = R_e[ai]

        # Fill COO for K (each element owns its slice — no race condition)
        base = e * dpe * dpe
        for ai in range(dpe):
            for bj in range(dpe):
                idx = base + ai * dpe + bj
                rows[idx] = dofs_all[e, ai]
                cols[idx] = dofs_all[e, bj]
                vals[idx] = K_e[ai, bj]


# ---------------------------------------------------------------------------
# Min Jacobian — parallel over elements
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def min_jacobian_loop(elements, u_mat, dN_all, F_g_inv_all):
    """
    Compute minimum det(F_e) over all elements (parallel).

    Parameters
    ----------
    elements    : (n_elems, 4)
    u_mat       : (n_nodes, 3)
    dN_all      : (n_elems, 4, 3)
    F_g_inv_all : (n_elems, 3, 3)

    Returns
    -------
    min_J : float
    """
    n_elems = elements.shape[0]
    J_all = np.empty(n_elems)

    for e in nb.prange(n_elems):
        F = np.zeros((3, 3))
        for i in range(3):
            F[i, i] = 1.0
        for a in range(4):
            nd = elements[e, a]
            for i in range(3):
                for j in range(3):
                    F[i, j] += u_mat[nd, i] * dN_all[e, a, j]

        F_e = _matmul3(F, F_g_inv_all[e])
        J_all[e] = _det3(F_e)

    return J_all.min()


# ---------------------------------------------------------------------------
# Warm-up: trigger JIT compilation at import time (runs once, cached to disk)
# ---------------------------------------------------------------------------

def warmup():
    """
    Trigger Numba compilation on small dummy data so the first real call is fast.
    Called automatically at module import.
    """
    n, m = 4, 1
    _nodes   = np.zeros((n, 3))
    _nodes[1, 0] = 1.0; _nodes[2, 1] = 1.0; _nodes[3, 2] = 1.0
    _elems   = np.array([[0, 1, 2, 3]], dtype=np.int32)
    _u_mat   = np.zeros((n, 3))
    _g       = np.ones(m)
    _mu      = np.ones(m)
    _lam     = np.ones(m)
    _dN      = np.zeros((m, 4, 3)); _dN[0, 1, 0] = 1.0
    _vols    = np.array([1.0/6.0])
    _Fginv   = np.zeros((m, 3, 3))
    for i in range(3): _Fginv[0, i, i] = 1.0
    _rows    = np.zeros(m * 144, dtype=np.int32)
    _cols    = np.zeros(m * 144, dtype=np.int32)
    _vals    = np.zeros(m * 144)
    _R_all   = np.zeros((m, 12))
    _dofs_all = np.zeros((m, 12), dtype=np.int32)
    _ok_all  = np.ones(m, dtype=np.bool_)
    assemble_loop(_nodes, _elems, _u_mat, _g, _mu, _lam,
                  _dN, _vols, _Fginv, _rows, _cols, _vals,
                  _R_all, _dofs_all, _ok_all)
    min_jacobian_loop(_elems, _u_mat, _dN, _Fginv)


warmup()
