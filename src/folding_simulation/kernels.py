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
def _pk1_only(F_e, mu, lam):
    """
    First Piola-Kirchhoff stress — Tallinen 2014 Eq. 1 (no material tangent).

    W = mu/2*(I1*J^{-2/3} - 3) + K/2*(J-1)^2,  K = lam + 2*mu/3

    P = c1*F + c2*F^{-T}
      c1 = mu*J^{-2/3}
      c2 = K*(J-1)*J - c1*I1/3            (raw I1; chain rule, see material.py)

    Returns
    -------
    P  : (3, 3)
    ok : bool  — False if J <= 0
    """
    J = _det3(F_e)
    ok = J > 0.0
    if not ok:
        return np.zeros((3, 3)), ok
    K   = lam + 2.0 / 3.0 * mu
    J23 = J ** (-2.0 / 3.0)
    I1  = 0.0
    for i in range(3):
        for j in range(3):
            I1 += F_e[i, j] * F_e[i, j]
    c1 = mu * J23
    c2 = K * (J - 1.0) * J - c1 * I1 / 3.0
    F_inv = _inv3(F_e)
    P = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            P[i, j] = c1 * F_e[i, j] + c2 * F_inv[j, i]   # F_inv[j,i] = F^{-T}[i,j]
    return P, ok


@nb.njit(cache=True)
def _pk1_and_tangent(F_e, mu, lam):
    """
    PK1 stress and material tangent — Tallinen 2014 Eq. 1.

    P = c1*F + c2*F^{-T}

    A[i,j,k,l] =
        c1*delta_ik*delta_jl
      - 2*c1/3 * (F[i,j]*F^{-T}[k,l] + F^{-T}[i,j]*F[k,l])
      + c3 * F^{-T}[i,j]*F^{-T}[k,l]
      - c2 * F^{-1}[j,k]*F^{-1}[l,i]

    where c3 = K*(2J-1)*J + 2*c1*I1/9   (raw I1; chain rule, see material.py)

    Returns
    -------
    P   : (3, 3)
    A   : (3, 3, 3, 3)
    ok  : bool  — False if J <= 0
    """
    J = _det3(F_e)
    ok = J > 0.0
    if not ok:
        return np.zeros((3, 3)), np.zeros((3, 3, 3, 3)), ok

    K   = lam + 2.0 / 3.0 * mu
    J23 = J ** (-2.0 / 3.0)
    I1  = 0.0
    for i in range(3):
        for j in range(3):
            I1 += F_e[i, j] * F_e[i, j]
    c1 = mu * J23
    c2 = K * (J - 1.0) * J - c1 * I1 / 3.0
    c3 = K * (2.0 * J - 1.0) * J + 2.0 * c1 * I1 / 9.0

    F_inv = _inv3(F_e)
    P = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            P[i, j] = c1 * F_e[i, j] + c2 * F_inv[j, i]

    A = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            FiT_ij = F_inv[j, i]   # F^{-T}[i,j]
            for k in range(3):
                for l in range(3):
                    FiT_kl = F_inv[l, k]   # F^{-T}[k,l]
                    t1 = c1 if (i == k and j == l) else 0.0
                    t2 = -2.0 * c1 / 3.0 * (F_e[i, j] * FiT_kl + FiT_ij * F_e[k, l])
                    t3 = c3 * FiT_ij * FiT_kl
                    t4 = -c2 * F_inv[j, k] * F_inv[l, i]
                    A[i, j, k, l] = t1 + t2 + t3 + t4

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
# Residual-only loop — CST (2D plane-strain triangle, native 2D DOFs)
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def residual_only_loop_cst(
    elements, u_mat,
    mu_field, lam_field,
    dN_all, areas, F_g_inv_all,
    R_all, dofs_all, ok_all,
):
    """
    Parallel residual assembly for 2D constant-strain triangle (CST) elements.

    Plane-strain: F_3d is built from the 2D displacement gradient with F_zz=1.
    F_g_inv is still 3×3 (growth tensor acts in 3D), but only the x-y block
    of the pullback contributes to the in-plane residual.

    Parameters
    ----------
    elements    : (n_elems, 3)  int32  triangle connectivity
    u_mat       : (n_nodes, 2)         in-plane displacements
    mu_field    : (n_elems,)
    lam_field   : (n_elems,)
    dN_all      : (n_elems, 3, 2)      shape function gradients dN_a/dX_j
    areas       : (n_elems,)           element areas (= |det J| / 2)
    F_g_inv_all : (n_elems, 3, 3)      inverse growth tensors (3D, plane-strain)
    R_all       : (n_elems, 6)         per-element residuals  (output)
    dofs_all    : (n_elems, 6)  int32  per-element DOF indices (output)
    ok_all      : (n_elems,)    bool   inversion flags         (output)
    """
    n_elems = elements.shape[0]

    for e in nb.prange(n_elems):
        # Gather 2D displacements
        u_e = np.empty((3, 2))
        for a in range(3):
            nd = elements[e, a]
            u_e[a, 0] = u_mat[nd, 0]
            u_e[a, 1] = u_mat[nd, 1]

        # DOF indices: 2*node + direction
        for a in range(3):
            nd = elements[e, a]
            dofs_all[e, 2*a]     = 2*nd
            dofs_all[e, 2*a + 1] = 2*nd + 1

        # In-plane displacement gradient H[i,j] = sum_a u_e[a,i] * dN[a,j]
        H00 = 0.0; H01 = 0.0; H10 = 0.0; H11 = 0.0
        for a in range(3):
            H00 += u_e[a, 0] * dN_all[e, a, 0]
            H01 += u_e[a, 0] * dN_all[e, a, 1]
            H10 += u_e[a, 1] * dN_all[e, a, 0]
            H11 += u_e[a, 1] * dN_all[e, a, 1]

        # 3D deformation gradient for plane-strain: F_zz = 1, no z-coupling
        F = np.zeros((3, 3))
        F[0, 0] = 1.0 + H00
        F[0, 1] = H01
        F[1, 0] = H10
        F[1, 1] = 1.0 + H11
        F[2, 2] = 1.0

        # Elastic gradient F_e = F @ F_g_inv
        F_e = _matmul3(F, F_g_inv_all[e])
        P, ok = _pk1_only(F_e, mu_field[e], lam_field[e])
        ok_all[e] = ok

        if not ok:
            for ai in range(6):
                R_all[e, ai] = 0.0
            continue

        # Pull-back for in-plane rows/cols only:
        # P_F[i,j] = sum_m P[i,m] * F_g_inv[j,m]  for i,j in {0,1}
        P_F00 = 0.0; P_F01 = 0.0; P_F10 = 0.0; P_F11 = 0.0
        for m in range(3):
            P_F00 += P[0, m] * F_g_inv_all[e, 0, m]
            P_F01 += P[0, m] * F_g_inv_all[e, 1, m]
            P_F10 += P[1, m] * F_g_inv_all[e, 0, m]
            P_F11 += P[1, m] * F_g_inv_all[e, 1, m]

        # Element residual: R[a,i] = sum_{j in {0,1}} P_F[i,j]*dN[a,j]*area
        area_e = areas[e]
        for a in range(3):
            R_all[e, 2*a]     = (P_F00*dN_all[e,a,0] + P_F01*dN_all[e,a,1]) * area_e
            R_all[e, 2*a + 1] = (P_F10*dN_all[e,a,0] + P_F11*dN_all[e,a,1]) * area_e


# ---------------------------------------------------------------------------
# CST residual + scatter + norm — all in one Numba call (explicit DR fast path)
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def residual_cst_fast(
    elements, u_mat,
    mu_field, lam_field,
    dN_all, areas, F_g_inv_all,
    R_all, dofs_all, ok_all,
):
    """
    Parallel CST residual assembly into R_all/dofs_all (same as residual_only_loop_cst).

    Separated from scatter so that dofs_all can be precomputed once and reused.
    R_all is overwritten in-place; caller must zero R_global and scatter separately
    — OR use assemble_and_scatter_cst for the all-in-one path.
    """
    n_elems = elements.shape[0]
    for e in nb.prange(n_elems):
        nd0 = elements[e, 0]; nd1 = elements[e, 1]; nd2 = elements[e, 2]

        H00 = u_mat[nd0,0]*dN_all[e,0,0] + u_mat[nd1,0]*dN_all[e,1,0] + u_mat[nd2,0]*dN_all[e,2,0]
        H01 = u_mat[nd0,0]*dN_all[e,0,1] + u_mat[nd1,0]*dN_all[e,1,1] + u_mat[nd2,0]*dN_all[e,2,1]
        H10 = u_mat[nd0,1]*dN_all[e,0,0] + u_mat[nd1,1]*dN_all[e,1,0] + u_mat[nd2,1]*dN_all[e,2,0]
        H11 = u_mat[nd0,1]*dN_all[e,0,1] + u_mat[nd1,1]*dN_all[e,1,1] + u_mat[nd2,1]*dN_all[e,2,1]

        F = np.zeros((3, 3))
        F[0, 0] = 1.0 + H00; F[0, 1] = H01
        F[1, 0] = H10;        F[1, 1] = 1.0 + H11
        F[2, 2] = 1.0

        F_e = _matmul3(F, F_g_inv_all[e])
        P, ok = _pk1_only(F_e, mu_field[e], lam_field[e])
        ok_all[e] = ok

        if not ok:
            R_all[e, 0] = 0.0; R_all[e, 1] = 0.0
            R_all[e, 2] = 0.0; R_all[e, 3] = 0.0
            R_all[e, 4] = 0.0; R_all[e, 5] = 0.0
            continue

        P_F00 = P[0,0]*F_g_inv_all[e,0,0] + P[0,1]*F_g_inv_all[e,0,1] + P[0,2]*F_g_inv_all[e,0,2]
        P_F01 = P[0,0]*F_g_inv_all[e,1,0] + P[0,1]*F_g_inv_all[e,1,1] + P[0,2]*F_g_inv_all[e,1,2]
        P_F10 = P[1,0]*F_g_inv_all[e,0,0] + P[1,1]*F_g_inv_all[e,0,1] + P[1,2]*F_g_inv_all[e,0,2]
        P_F11 = P[1,0]*F_g_inv_all[e,1,0] + P[1,1]*F_g_inv_all[e,1,1] + P[1,2]*F_g_inv_all[e,1,2]

        ae = areas[e]
        R_all[e, 0] = (P_F00*dN_all[e,0,0] + P_F01*dN_all[e,0,1]) * ae
        R_all[e, 1] = (P_F10*dN_all[e,0,0] + P_F11*dN_all[e,0,1]) * ae
        R_all[e, 2] = (P_F00*dN_all[e,1,0] + P_F01*dN_all[e,1,1]) * ae
        R_all[e, 3] = (P_F10*dN_all[e,1,0] + P_F11*dN_all[e,1,1]) * ae
        R_all[e, 4] = (P_F00*dN_all[e,2,0] + P_F01*dN_all[e,2,1]) * ae
        R_all[e, 5] = (P_F10*dN_all[e,2,0] + P_F11*dN_all[e,2,1]) * ae


@nb.njit(cache=True)
def precompute_dofs_cst(elements, n_nodes):
    """Precompute per-element DOF index table for CST mesh (2 DOFs/node)."""
    n_elems = elements.shape[0]
    dofs_all = np.empty((n_elems, 6), dtype=np.int32)
    for e in range(n_elems):
        for a in range(3):
            nd = elements[e, a]
            dofs_all[e, 2*a]     = 2*nd
            dofs_all[e, 2*a + 1] = 2*nd + 1
    return dofs_all


@nb.njit(cache=True)
def scatter_cst(R_all, dofs_all, R_global):
    """Scatter per-element residuals into global R (serial, avoids np.add.at overhead)."""
    n_elems = R_all.shape[0]
    for e in range(n_elems):
        for ai in range(6):
            R_global[dofs_all[e, ai]] += R_all[e, ai]


@nb.njit(cache=True)
def precompute_dofs_tet(elements, n_nodes):
    """Precompute per-element DOF index table for tet mesh (3 DOFs/node)."""
    n_elems = elements.shape[0]
    dofs_all = np.empty((n_elems, 12), dtype=np.int32)
    for e in range(n_elems):
        for a in range(4):
            nd = elements[e, a]
            dofs_all[e, 3*a]     = 3*nd
            dofs_all[e, 3*a + 1] = 3*nd + 1
            dofs_all[e, 3*a + 2] = 3*nd + 2
    return dofs_all


# ---------------------------------------------------------------------------
# Residual-only loop — parallel, no stiffness matrix (explicit solver, tet)
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, cache=True)
def residual_only_loop(
    elements, u_mat,
    mu_field, lam_field,
    dN_all, vols, F_g_inv_all,
    R_all, dofs_all, ok_all,
):
    """
    Parallel residual assembly without stiffness computation.

    Skips the material tangent A (the inner 3³×3³ loop), making each element
    kernel ~3–4× cheaper than assemble_loop. Used by explicit_dr which does
    not need K.

    Parameters
    ----------
    elements     : (n_elems, 4)  int32
    u_mat        : (n_nodes, 3)
    mu_field     : (n_elems,)
    lam_field    : (n_elems,)
    dN_all       : (n_elems, 4, 3)
    vols         : (n_elems,)
    F_g_inv_all  : (n_elems, 3, 3)
    R_all        : (n_elems, 12)  float64  — per-element residuals (output)
    dofs_all     : (n_elems, 12)  int32    — per-element DOF indices (output)
    ok_all       : (n_elems,)     bool     — inversion flags (output)
    """
    n_elems = elements.shape[0]

    for e in nb.prange(n_elems):
        # Gather nodal displacements
        u_e = np.empty((4, 3))
        for a in range(4):
            nd = elements[e, a]
            for i in range(3):
                u_e[a, i] = u_mat[nd, i]

        # Total deformation gradient F = I + u_e^T @ dN
        F = np.zeros((3, 3))
        for i in range(3):
            F[i, i] = 1.0
        for a in range(4):
            for i in range(3):
                for j in range(3):
                    F[i, j] += u_e[a, i] * dN_all[e, a, j]

        F_e = _matmul3(F, F_g_inv_all[e])
        P, ok = _pk1_only(F_e, mu_field[e], lam_field[e])
        ok_all[e] = ok

        # DOF indices
        for a in range(4):
            nd = elements[e, a]
            dofs_all[e, 3*a + 0] = 3*nd
            dofs_all[e, 3*a + 1] = 3*nd + 1
            dofs_all[e, 3*a + 2] = 3*nd + 2

        if not ok:
            for ai in range(12):
                R_all[e, ai] = 0.0
            continue

        # Pull-back: P_F[i,j] = sum_m P[i,m] * F_g_inv[j,m]  (= P @ F_g_inv^T)
        P_F = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                for m in range(3):
                    P_F[i, j] += P[i, m] * F_g_inv_all[e, j, m]

        # Element residual: R_e[a,i] = sum_j P_F[i,j] * dN[a,j] * vol
        for a in range(4):
            for i in range(3):
                s = 0.0
                for j in range(3):
                    s += P_F[i, j] * dN_all[e, a, j]
                R_all[e, 3*a + i] = s * vols[e]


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
# Strain energy — CST (2D plane-strain triangle, parallel over elements)
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _strain_energy_neo_hookean(F_e, mu, lam):
    """
    Tallinen Neo-Hookean strain energy density W(F_e).

    W = mu/2*(I1*J^{-2/3} - 3) + K/2*(J-1)^2

    Returns (W, ok) where ok=False if J <= 0.
    """
    J = _det3(F_e)
    if J <= 0.0:
        return 0.0, False
    K   = lam + 2.0 / 3.0 * mu
    J23 = J ** (-2.0 / 3.0)
    I1  = 0.0
    for i in range(3):
        for j in range(3):
            I1 += F_e[i, j] * F_e[i, j]
    W = 0.5 * mu * (I1 * J23 - 3.0) + 0.5 * K * (J - 1.0) * (J - 1.0)
    return W, True


@nb.njit(parallel=True, cache=True)
def energy_loop_cst(elements, u_mat, mu_field, lam_field, dN_all, areas, F_g_inv_all):
    """
    Total strain energy for CST mesh — parallel over elements.

    Parameters
    ----------
    elements    : (n_elems, 3)  int32
    u_mat       : (n_nodes, 2)  in-plane displacements
    mu_field    : (n_elems,)
    lam_field   : (n_elems,)
    dN_all      : (n_elems, 3, 2)  shape function gradients
    areas       : (n_elems,)       element areas
    F_g_inv_all : (n_elems, 3, 3)  inverse growth tensors

    Returns
    -------
    total_energy : float
    """
    n_elems = elements.shape[0]
    energies = np.zeros(n_elems)

    for e in nb.prange(n_elems):
        nd0 = elements[e, 0]; nd1 = elements[e, 1]; nd2 = elements[e, 2]

        H00 = u_mat[nd0,0]*dN_all[e,0,0] + u_mat[nd1,0]*dN_all[e,1,0] + u_mat[nd2,0]*dN_all[e,2,0]
        H01 = u_mat[nd0,0]*dN_all[e,0,1] + u_mat[nd1,0]*dN_all[e,1,1] + u_mat[nd2,0]*dN_all[e,2,1]
        H10 = u_mat[nd0,1]*dN_all[e,0,0] + u_mat[nd1,1]*dN_all[e,1,0] + u_mat[nd2,1]*dN_all[e,2,0]
        H11 = u_mat[nd0,1]*dN_all[e,0,1] + u_mat[nd1,1]*dN_all[e,1,1] + u_mat[nd2,1]*dN_all[e,2,1]

        F = np.zeros((3, 3))
        F[0, 0] = 1.0 + H00; F[0, 1] = H01
        F[1, 0] = H10;        F[1, 1] = 1.0 + H11
        F[2, 2] = 1.0

        F_e = _matmul3(F, F_g_inv_all[e])
        W, ok = _strain_energy_neo_hookean(F_e, mu_field[e], lam_field[e])
        if ok:
            energies[e] = W * areas[e]

    return energies.sum()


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
    # Warm up residual-only loop — tet (for explicit solver)
    _R_all_r    = np.zeros((m, 12))
    _dofs_all_r = np.zeros((m, 12), dtype=np.int32)
    _ok_all_r   = np.ones(m, dtype=np.bool_)
    residual_only_loop(_elems, _u_mat, _mu, _lam,
                       _dN, _vols, _Fginv,
                       _R_all_r, _dofs_all_r, _ok_all_r)

    # Warm up CST residual loops (2D triangle elements)
    _elems_cst   = np.array([[0, 1, 2]], dtype=np.int32)
    _u_mat_cst   = np.zeros((3, 2))
    _dN_cst      = np.zeros((1, 3, 2)); _dN_cst[0, 1, 0] = 1.0; _dN_cst[0, 2, 1] = 1.0
    _areas       = np.array([0.5])
    _R_cst       = np.zeros((1, 6))
    _dofs_cst    = np.zeros((1, 6), dtype=np.int32)
    _ok_cst      = np.ones(1, dtype=np.bool_)
    residual_only_loop_cst(_elems_cst, _u_mat_cst, _mu[:1], _lam[:1],
                           _dN_cst, _areas, _Fginv,
                           _R_cst, _dofs_cst, _ok_cst)
    # Fast CST path (used by explicit_dr)
    _dofs_cst2 = precompute_dofs_cst(_elems_cst, 3)
    residual_cst_fast(_elems_cst, _u_mat_cst, _mu[:1], _lam[:1],
                      _dN_cst, _areas, _Fginv,
                      _R_cst, _dofs_cst2, _ok_cst)
    _R_g = np.zeros(6)
    scatter_cst(_R_cst, _dofs_cst2, _R_g)
    # Warm up energy kernel
    energy_loop_cst(_elems_cst, _u_mat_cst, _mu[:1], _lam[:1],
                    _dN_cst, _areas, _Fginv)


warmup()
