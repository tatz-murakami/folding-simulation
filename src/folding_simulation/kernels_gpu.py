"""
CUDA kernels for the explicit DR solver — GPU acceleration.

Mirrors the CPU kernels in kernels.py but runs on NVIDIA GPU via Numba CUDA.
CuPy is used for array management and reduction operations (norm, velocity update).

Design
------
- All arrays are transferred to GPU once before the DR loop (not per-iteration).
- Only scalars (res_sq, inversion flag) are transferred GPU→CPU each iteration.
- residual_cst_gpu: 1 thread per element, writes to R_all[e,:] (no write conflict).
- scatter_cst_gpu: 1 thread per element, uses atomic.add for shared DOFs.
- velocity/position updates use CuPy in-place operations (no kernel launch overhead).

Usage
-----
    from folding_simulation.kernels_gpu import (
        residual_cst_gpu, scatter_cst_gpu, warmup_gpu, HAS_GPU
    )
    if not HAS_GPU:
        raise RuntimeError("CUDA not available")
"""

import math
import numpy as np

try:
    import cupy as cp
    from numba import cuda, float64, int32, boolean
    HAS_GPU = cuda.is_available()
except ImportError:
    HAS_GPU = False


if HAS_GPU:
    # -----------------------------------------------------------------------
    # CUDA device helpers — inlined 3×3 linear algebra
    # -----------------------------------------------------------------------

    @cuda.jit(device=True)
    def _det3_cuda(A):
        return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
              - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
              + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))


    @cuda.jit(device=True)
    def _inv3_cuda(A, B):
        """Closed-form inverse of 3×3 A, written into pre-allocated B."""
        d = _det3_cuda(A)
        B[0, 0] =  (A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1]) / d
        B[1, 0] = -(A[1, 0]*A[2, 2] - A[1, 2]*A[2, 0]) / d
        B[2, 0] =  (A[1, 0]*A[2, 1] - A[1, 1]*A[2, 0]) / d
        B[0, 1] = -(A[0, 1]*A[2, 2] - A[0, 2]*A[2, 1]) / d
        B[1, 1] =  (A[0, 0]*A[2, 2] - A[0, 2]*A[2, 0]) / d
        B[2, 1] = -(A[0, 0]*A[2, 1] - A[0, 1]*A[2, 0]) / d
        B[0, 2] =  (A[0, 1]*A[1, 2] - A[0, 2]*A[1, 1]) / d
        B[1, 2] = -(A[0, 0]*A[1, 2] - A[0, 2]*A[1, 0]) / d
        B[2, 2] =  (A[0, 0]*A[1, 1] - A[0, 1]*A[1, 0]) / d


    @cuda.jit(device=True)
    def _matmul3_cuda(A, B, C):
        """C = A @ B for 3×3 matrices (C must be pre-allocated and zeroed)."""
        for i in range(3):
            for j in range(3):
                s = 0.0
                for k in range(3):
                    s += A[i, k] * B[k, j]
                C[i, j] = s


    # -----------------------------------------------------------------------
    # Main CUDA kernel — CST residual assembly (1 thread per element)
    # -----------------------------------------------------------------------

    @cuda.jit
    def residual_cst_gpu(
        elements, u_mat,
        mu_field, lam_field,
        dN_all, areas, F_g_inv_all,
        R_all, ok_all,
    ):
        """
        CUDA kernel: CST residual assembly, 1 thread per element.

        Equivalent to residual_cst_fast() in kernels.py.

        Parameters (all device arrays)
        ----------
        elements    : (n_elems, 3)  int32
        u_mat       : (n_nodes, 2)  float64
        mu_field    : (n_elems,)
        lam_field   : (n_elems,)
        dN_all      : (n_elems, 3, 2)
        areas       : (n_elems,)
        F_g_inv_all : (n_elems, 3, 3)
        R_all       : (n_elems, 6)   — output, pre-zeroed by caller
        ok_all      : (n_elems,)  bool — output, pre-set to True by caller
        """
        e = cuda.grid(1)
        if e >= elements.shape[0]:
            return

        nd0 = elements[e, 0]
        nd1 = elements[e, 1]
        nd2 = elements[e, 2]

        # In-plane displacement gradient H = u_e^T @ dN (2×2 in-plane)
        H00 = (u_mat[nd0, 0] * dN_all[e, 0, 0]
             + u_mat[nd1, 0] * dN_all[e, 1, 0]
             + u_mat[nd2, 0] * dN_all[e, 2, 0])
        H01 = (u_mat[nd0, 0] * dN_all[e, 0, 1]
             + u_mat[nd1, 0] * dN_all[e, 1, 1]
             + u_mat[nd2, 0] * dN_all[e, 2, 1])
        H10 = (u_mat[nd0, 1] * dN_all[e, 0, 0]
             + u_mat[nd1, 1] * dN_all[e, 1, 0]
             + u_mat[nd2, 1] * dN_all[e, 2, 0])
        H11 = (u_mat[nd0, 1] * dN_all[e, 0, 1]
             + u_mat[nd1, 1] * dN_all[e, 1, 1]
             + u_mat[nd2, 1] * dN_all[e, 2, 1])

        # 3D plane-strain deformation gradient F
        F = cuda.local.array((3, 3), dtype=float64)
        F[0, 0] = 1.0 + H00;  F[0, 1] = H01;       F[0, 2] = 0.0
        F[1, 0] = H10;         F[1, 1] = 1.0 + H11; F[1, 2] = 0.0
        F[2, 0] = 0.0;         F[2, 1] = 0.0;        F[2, 2] = 1.0

        # Elastic gradient F_e = F @ F_g_inv
        Fg = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                Fg[i, j] = F_g_inv_all[e, i, j]

        F_e = cuda.local.array((3, 3), dtype=float64)
        _matmul3_cuda(F, Fg, F_e)

        # det(F_e)
        J = _det3_cuda(F_e)
        if J <= 0.0:
            ok_all[e] = False
            for ai in range(6):
                R_all[e, ai] = 0.0
            return

        # PK1 stress: P = c1*F_e + c2*F_e^{-T}
        mu  = mu_field[e]
        lam = lam_field[e]
        K   = lam + 2.0 / 3.0 * mu
        J23 = J ** (-2.0 / 3.0)
        I1  = 0.0
        for i in range(3):
            for j in range(3):
                I1 += F_e[i, j] * F_e[i, j]
        I1bar = I1 * J23
        c1 = mu * J23
        c2 = K * (J - 1.0) * J - c1 * I1bar / 3.0

        F_inv = cuda.local.array((3, 3), dtype=float64)
        _inv3_cuda(F_e, F_inv)

        P = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                P[i, j] = c1 * F_e[i, j] + c2 * F_inv[j, i]  # F_inv[j,i] = F^{-T}[i,j]

        # Pull-back: P_F[i,j] = sum_m P[i,m]*F_g_inv[j,m]  for i,j in {0,1}
        P_F00 = (P[0, 0]*F_g_inv_all[e, 0, 0]
               + P[0, 1]*F_g_inv_all[e, 0, 1]
               + P[0, 2]*F_g_inv_all[e, 0, 2])
        P_F01 = (P[0, 0]*F_g_inv_all[e, 1, 0]
               + P[0, 1]*F_g_inv_all[e, 1, 1]
               + P[0, 2]*F_g_inv_all[e, 1, 2])
        P_F10 = (P[1, 0]*F_g_inv_all[e, 0, 0]
               + P[1, 1]*F_g_inv_all[e, 0, 1]
               + P[1, 2]*F_g_inv_all[e, 0, 2])
        P_F11 = (P[1, 0]*F_g_inv_all[e, 1, 0]
               + P[1, 1]*F_g_inv_all[e, 1, 1]
               + P[1, 2]*F_g_inv_all[e, 1, 2])

        # Element residual R[a,i] = sum_j P_F[i,j]*dN[a,j]*area
        ae = areas[e]
        R_all[e, 0] = (P_F00*dN_all[e, 0, 0] + P_F01*dN_all[e, 0, 1]) * ae
        R_all[e, 1] = (P_F10*dN_all[e, 0, 0] + P_F11*dN_all[e, 0, 1]) * ae
        R_all[e, 2] = (P_F00*dN_all[e, 1, 0] + P_F01*dN_all[e, 1, 1]) * ae
        R_all[e, 3] = (P_F10*dN_all[e, 1, 0] + P_F11*dN_all[e, 1, 1]) * ae
        R_all[e, 4] = (P_F00*dN_all[e, 2, 0] + P_F01*dN_all[e, 2, 1]) * ae
        R_all[e, 5] = (P_F10*dN_all[e, 2, 0] + P_F11*dN_all[e, 2, 1]) * ae


    # -----------------------------------------------------------------------
    # CUDA scatter kernel — atomic add (1 thread per element)
    # -----------------------------------------------------------------------

    @cuda.jit
    def scatter_cst_gpu(R_all, dofs_all, R_global):
        """
        CUDA scatter: R_all → R_global via atomic.add (handles shared DOFs).

        1 thread per element; 6 atomic adds per thread.
        """
        e = cuda.grid(1)
        if e >= R_all.shape[0]:
            return
        for i in range(6):
            cuda.atomic.add(R_global, dofs_all[e, i], R_all[e, i])


    # -----------------------------------------------------------------------
    # CUDA kernel — tet (3D) residual assembly (1 thread per element)
    # -----------------------------------------------------------------------

    @cuda.jit
    def residual_tet_gpu(
        elements, u_mat,
        mu_field, lam_field,
        dN_all, vols, F_g_inv_all,
        R_all, ok_all,
    ):
        """
        CUDA kernel: linear-tet residual assembly, 1 thread per element.

        Equivalent to residual_only_loop() in kernels.py.

        Parameters (all device arrays)
        ----------
        elements    : (n_elems, 4)  int32
        u_mat       : (n_nodes, 3)  float64
        mu_field    : (n_elems,)
        lam_field   : (n_elems,)
        dN_all      : (n_elems, 4, 3)
        vols        : (n_elems,)
        F_g_inv_all : (n_elems, 3, 3)
        R_all       : (n_elems, 12)  — output, pre-zeroed by caller
        ok_all      : (n_elems,) bool — output, pre-set to True by caller
        """
        e = cuda.grid(1)
        if e >= elements.shape[0]:
            return

        # Gather nodal displacements (4 nodes × 3 components)
        u_e = cuda.local.array((4, 3), dtype=float64)
        for a in range(4):
            nd = elements[e, a]
            u_e[a, 0] = u_mat[nd, 0]
            u_e[a, 1] = u_mat[nd, 1]
            u_e[a, 2] = u_mat[nd, 2]

        # F = I + u_e^T @ dN (full 3×3 — no plane-strain shortcut)
        F = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                F[i, j] = 1.0 if i == j else 0.0
        for a in range(4):
            for i in range(3):
                for j in range(3):
                    F[i, j] += u_e[a, i] * dN_all[e, a, j]

        # F_e = F @ F_g_inv
        Fg = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                Fg[i, j] = F_g_inv_all[e, i, j]

        F_e = cuda.local.array((3, 3), dtype=float64)
        _matmul3_cuda(F, Fg, F_e)

        # det(F_e); flag inversion and zero residual on failure
        J = _det3_cuda(F_e)
        if J <= 0.0:
            ok_all[e] = False
            for ai in range(12):
                R_all[e, ai] = 0.0
            return

        # Neo-Hookean PK1: P = c1*F_e + c2*F_e^{-T}
        mu  = mu_field[e]
        lam = lam_field[e]
        K   = lam + 2.0 / 3.0 * mu
        J23 = J ** (-2.0 / 3.0)
        I1  = 0.0
        for i in range(3):
            for j in range(3):
                I1 += F_e[i, j] * F_e[i, j]
        I1bar = I1 * J23
        c1 = mu * J23
        c2 = K * (J - 1.0) * J - c1 * I1bar / 3.0

        F_inv = cuda.local.array((3, 3), dtype=float64)
        _inv3_cuda(F_e, F_inv)

        P = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                P[i, j] = c1 * F_e[i, j] + c2 * F_inv[j, i]   # F_inv[j,i] = F^{-T}[i,j]

        # Pull-back to reference: P_F[i,j] = sum_m P[i,m] * F_g_inv[j,m]
        # (full 3×3; the CST version reduced to 2×2 because z-dofs were locked).
        P_F = cuda.local.array((3, 3), dtype=float64)
        for i in range(3):
            for j in range(3):
                s = 0.0
                for m in range(3):
                    s += P[i, m] * F_g_inv_all[e, j, m]
                P_F[i, j] = s

        # Element residual: R_e[a, i] = sum_j P_F[i,j] * dN[e,a,j] * vol[e]
        vol = vols[e]
        for a in range(4):
            for i in range(3):
                s = 0.0
                for j in range(3):
                    s += P_F[i, j] * dN_all[e, a, j]
                R_all[e, 3*a + i] = s * vol


    @cuda.jit
    def scatter_tet_gpu(R_all, dofs_all, R_global):
        """Scatter per-element tet residuals into R_global. 12 atomic adds per thread."""
        e = cuda.grid(1)
        if e >= R_all.shape[0]:
            return
        for i in range(12):
            cuda.atomic.add(R_global, dofs_all[e, i], R_all[e, i])


    # -----------------------------------------------------------------------
    # Warm-up: trigger JIT compilation at import time
    # -----------------------------------------------------------------------

    def warmup_gpu():
        """Trigger CUDA JIT compilation on small dummy data."""
        n_elems = 4
        n_nodes = 4

        elems  = cp.zeros((n_elems, 3), dtype=cp.int32)
        u_mat  = cp.zeros((n_nodes, 2), dtype=cp.float64)
        mu_f   = cp.ones(n_elems, dtype=cp.float64)
        lam_f  = cp.ones(n_elems, dtype=cp.float64)
        dN     = cp.zeros((n_elems, 3, 2), dtype=cp.float64)
        dN[:, 1, 0] = 1.0;  dN[:, 2, 1] = 1.0
        areas  = cp.full(n_elems, 0.5, dtype=cp.float64)
        Fginv  = cp.zeros((n_elems, 3, 3), dtype=cp.float64)
        for i in range(3):
            Fginv[:, i, i] = 1.0
        dofs   = cp.zeros((n_elems, 6), dtype=cp.int32)
        R_all  = cp.zeros((n_elems, 6), dtype=cp.float64)
        ok_all = cp.ones(n_elems, dtype=cp.bool_)
        R_g    = cp.zeros(2 * n_nodes, dtype=cp.float64)

        threads = 256
        blocks  = max(1, (n_elems + threads - 1) // threads)

        residual_cst_gpu[blocks, threads](
            elems, u_mat, mu_f, lam_f, dN, areas, Fginv, R_all, ok_all)
        scatter_cst_gpu[blocks, threads](R_all, dofs, R_g)

        # --- Warm-up the tet kernels too ---
        elems_t  = cp.zeros((n_elems, 4), dtype=cp.int32)
        for a in range(4):
            elems_t[:, a] = a   # all-zero nodes is fine for compilation
        u_mat_t  = cp.zeros((n_nodes, 3), dtype=cp.float64)
        dN_t     = cp.zeros((n_elems, 4, 3), dtype=cp.float64)
        dN_t[:, 1, 0] = 1.0
        dN_t[:, 2, 1] = 1.0
        dN_t[:, 3, 2] = 1.0
        vols_t   = cp.full(n_elems, 1.0 / 6.0, dtype=cp.float64)
        Fginv_t  = cp.zeros((n_elems, 3, 3), dtype=cp.float64)
        for i in range(3):
            Fginv_t[:, i, i] = 1.0
        dofs_t   = cp.zeros((n_elems, 12), dtype=cp.int32)
        R_all_t  = cp.zeros((n_elems, 12), dtype=cp.float64)
        ok_all_t = cp.ones(n_elems, dtype=cp.bool_)
        R_g_t    = cp.zeros(3 * n_nodes, dtype=cp.float64)

        residual_tet_gpu[blocks, threads](
            elems_t, u_mat_t, mu_f, lam_f, dN_t, vols_t, Fginv_t, R_all_t, ok_all_t)
        scatter_tet_gpu[blocks, threads](R_all_t, dofs_t, R_g_t)
        cp.cuda.Stream.null.synchronize()

    warmup_gpu()
