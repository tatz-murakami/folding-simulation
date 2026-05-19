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

import math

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
        # c2 uses raw I1 (NOT I1·J^{-2/3}) — see material.py chain-rule note.
        mu  = mu_field[e]
        lam = lam_field[e]
        K   = lam + 2.0 / 3.0 * mu
        J23 = J ** (-2.0 / 3.0)
        I1  = 0.0
        for i in range(3):
            for j in range(3):
                I1 += F_e[i, j] * F_e[i, j]
        c1 = mu * J23
        c2 = K * (J - 1.0) * J - c1 * I1 / 3.0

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
        material_model,
        vol_mode, p_node, J_e_cache,
        R_all, ok_all,
    ):
        """
        CUDA kernel: linear-tet residual assembly, 1 thread per element.

        Equivalent to residual_only_loop() in kernels.py.

        Parameters (all device arrays)
        ----------
        elements       : (n_elems, 4)  int32
        u_mat          : (n_nodes, 3)  float64
        mu_field       : (n_elems,)
        lam_field      : (n_elems,)
        dN_all         : (n_elems, 4, 3)
        vols           : (n_elems,)
        F_g_inv_all    : (n_elems, 3, 3)
        material_model : int — 0 tallinen (default), 1 tallinen_invertible.
                         See material.py for the formulas. On Tallinen,
                         J <= 0 sets ok_all=False and zeroes the row;
                         on tallinen_invertible, J <= 0 still sets
                         ok_all=False (warning flag) but the row is
                         filled with the |J|-extension stress.
        vol_mode       : int — 0 per-element volumetric pressure (default),
                         1 Bonet–Burton averaged nodal pressure. When 1,
                         `p_node` and `J_e_cache` must have been filled by
                         `nodal_pressure_tet_gpu` + CuPy reduction before
                         this kernel is launched.
        p_node         : (n_nodes,) float64 — averaged nodal pressure.
                         Unused when vol_mode == 0; pass a length-1 dummy.
        J_e_cache      : (n_elems,) float64 — cached J_e from Pass 1.
                         Unused when vol_mode == 0; pass a length-1 dummy.
        R_all          : (n_elems, 12)  — output, pre-zeroed by caller
        ok_all         : (n_elems,) bool — output, pre-set to True by caller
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

        # det(F_e); inversion handling depends on model:
        #   0 tallinen — energy undefined at J <= 0, hard abort.
        #   1 tallinen_invertible — Stomakhin |J|-extension well-defined
        #     at any J; warn-flag only, except |J|<1e-12 where F^{-1}
        #     overflows so we still zero and abort.
        J = _det3_cuda(F_e)
        if material_model == 1:
            if math.fabs(J) < 1e-12:
                ok_all[e] = False
                for ai in range(12):
                    R_all[e, ai] = 0.0
                return
            if J <= 0.0:
                ok_all[e] = False        # warning flag; keep computing
        else:
            if J <= 0.0:
                ok_all[e] = False
                for ai in range(12):
                    R_all[e, ai] = 0.0
                return

        # Neo-Hookean PK1: P = c1*F_e + c2*F_e^{-T}
        # c2 uses raw I1 (NOT I1·J^{-2/3}) — see material.py chain-rule note.
        mu  = mu_field[e]
        lam = lam_field[e]
        K   = lam + 2.0 / 3.0 * mu
        I1  = 0.0
        for i in range(3):
            for j in range(3):
                I1 += F_e[i, j] * F_e[i, j]
        if material_model == 0:           # tallinen
            J23     = J ** (-2.0 / 3.0)
            c1      = mu * J23
            c2_iso  = -c1 * I1 / 3.0
            # Per-element vs Bonet–Burton smoothed volumetric pressure.
            # Per-element: c2_vol = K(J−1)·J.
            # BB:          c2_vol = p_smooth · J, with p_smooth the
            # 4-node average of `p_node` (filled by Pass 1).
            if vol_mode == 0:
                c2_vol = K * (J - 1.0) * J
            else:
                p_smooth = 0.25 * (p_node[elements[e, 0]]
                                 + p_node[elements[e, 1]]
                                 + p_node[elements[e, 2]]
                                 + p_node[elements[e, 3]])
                c2_vol = p_smooth * J_e_cache[e]
            c2 = c2_iso + c2_vol
        else:                              # tallinen_invertible (1)
            aJ = math.fabs(J)
            J_MIN_INV = 0.05
            if aJ >= J_MIN_INV:
                f_J     = aJ ** (-2.0 / 3.0)
                c1      = mu * f_J
                c2_iso  = -c1 * I1 / 3.0
            else:
                # C¹ polynomial: f(J) = (4/3)Jm^{-2/3} − (1/3)Jm^{-8/3}·J²
                Jm23   = J_MIN_INV ** (-2.0 / 3.0)
                Jm83   = J_MIN_INV ** (-8.0 / 3.0)
                f_J    = (4.0 / 3.0) * Jm23 - (1.0 / 3.0) * Jm83 * J * J
                c1     = mu * f_J
                c2_iso = -(mu / 3.0) * I1 * Jm83 * J * J
            # Per-element volumetric for invertible: c2_vol = K(|J|−1)·|J|
            # (equivalently p_e·J with p_e = K(|J|−1)·sign(J), since
            # sign(J)·J = |J|). BB averages the *signed* p_e and uses
            # the same kinematic factor J: c2_vol_bb = p_smooth · J.
            if vol_mode == 0:
                c2_vol = K * (aJ - 1.0) * aJ
            else:
                p_smooth = 0.25 * (p_node[elements[e, 0]]
                                 + p_node[elements[e, 1]]
                                 + p_node[elements[e, 2]]
                                 + p_node[elements[e, 3]])
                c2_vol = p_smooth * J_e_cache[e]
            c2 = c2_iso + c2_vol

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
    # CUDA kernel — Bonet–Burton averaged nodal pressure (Pass 1)
    # 1 thread per element. Computes J_e and the element pressure p_e,
    # caches J_e for Pass 2, and atomic-scatters p_e·V_ref to each of the
    # 4 nodes' `p_num` bin. The denominator p_den (sum of V_ref over the
    # node star) is mesh-only — caller computes it once on the host.
    # -----------------------------------------------------------------------

    @cuda.jit
    def nodal_pressure_tet_gpu(
        elements, u_mat,
        mu_field, lam_field,
        dN_all, vols_ref, F_g_inv_all,
        material_model,
        J_e_cache, p_num, ok_all,
    ):
        """
        Pass-1 of Bonet–Burton smoothing for the 3D tet path.

        For each element:
          1. Compute F_e and J = det F_e (same as residual_tet_gpu).
          2. Cache J into J_e_cache so Pass 2 reuses bit-exact value.
          3. Guard inversion exactly as Pass 2 would:
               - tallinen (model=0): J ≤ 0 sets ok_all=False and skips
                 the scatter; caller aborts the step.
               - tallinen_invertible (model=1): |J| < 1e-12 is treated
                 the same; J ≤ 0 (but |J| ≥ 1e-12) sets ok_all=False
                 as a warning, scatter still happens with the signed
                 invertible pressure.
          4. Compute the element pressure:
               - tallinen:            p_e = K(J − 1).
               - tallinen_invertible: p_e = K(|J| − 1)·sign(J).
          5. Atomic-scatter `p_e · V_ref_e` to each of the 4 nodes'
             `p_num` bin. The denominator (sum of V_ref) is mesh-only
             and pre-computed on the host.

        Parameters (all device arrays)
        ----------
        elements       : (n_elems, 4)   int32
        u_mat          : (n_nodes, 3)   float64
        mu_field       : (n_elems,)     float64 — unused (kept for symmetry
                          with residual_tet_gpu's signature)
        lam_field      : (n_elems,)     float64 — K_e = lam + 2μ/3
        dN_all         : (n_elems, 4, 3) float64
        vols_ref       : (n_elems,)     float64 — reference (BB 1998 weighting)
        F_g_inv_all    : (n_elems, 3, 3) float64
        material_model : int — 0 tallinen, 1 tallinen_invertible
        J_e_cache      : (n_elems,)     float64 — OUTPUT, J_e per element
        p_num          : (n_nodes,)     float64 — accumulator, pre-zeroed
        ok_all         : (n_elems,)     bool   — OUTPUT, pre-set to True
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

        # F = I + u_e^T @ dN  (matches residual_tet_gpu)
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

        J = _det3_cuda(F_e)
        J_e_cache[e] = J

        # Inversion guard — mirror residual_tet_gpu's logic so the BB
        # path agrees on which elements abort vs warn.
        if material_model == 1:
            if math.fabs(J) < 1e-12:
                ok_all[e] = False
                return  # no scatter
            if J <= 0.0:
                ok_all[e] = False  # warning only; scatter still happens
        else:
            if J <= 0.0:
                ok_all[e] = False
                return  # no scatter; caller will reject the step

        # Element pressure for the volumetric energy gradient:
        #   tallinen:            p_e = K(J − 1).
        #   tallinen_invertible: p_e = K(|J| − 1)·sign(J).
        # In both, the volumetric PK1 term is `p_e · J · F^{-T}` (since
        # sign(J)·J = |J|), so Pass 2 uses `p_smooth · J_e_cache`.
        lam = lam_field[e]
        mu  = mu_field[e]
        K   = lam + 2.0 / 3.0 * mu
        if material_model == 0:
            p_e = K * (J - 1.0)
        else:
            aJ    = math.fabs(J)
            sgnJ  = 1.0 if J >= 0.0 else -1.0
            p_e   = K * (aJ - 1.0) * sgnJ

        w = vols_ref[e]  # BB 1998: reference-volume weighting
        contrib = p_e * w
        cuda.atomic.add(p_num, elements[e, 0], contrib)
        cuda.atomic.add(p_num, elements[e, 1], contrib)
        cuda.atomic.add(p_num, elements[e, 2], contrib)
        cuda.atomic.add(p_num, elements[e, 3], contrib)


    # -----------------------------------------------------------------------
    # CUDA kernel — 3D pial self-contact (Tallinen, p. 12671)
    # 1 thread per (face, pial-node) pair; brute-force pair scan.
    # -----------------------------------------------------------------------

    @cuda.jit
    def pial_contact_kernel(
        pial_node_idx,     # (n_pial,)            int32
        pial_faces,        # (n_face, 3)          int32
        allowed_pairs,     # (n_pial, n_face)     bool
        ref_side,          # (n_pial, n_face)     int8 — ±1 per pair
                           # (ignored when sided=0; pass length-1 dummy)
        nodes,             # (n_nodes, 3)         float64  — reference
        u_mat,             # (n_nodes, 3)         float64  — displacement
        h,                 # scalar               float64
        K_a2,              # scalar K · a²        float64
        mode,              # 0 = sharp, 1 = smooth  int32
        sided,             # int32 contact mode:
                           #   0 = off          (Tallinen symmetric)
                           #   1 = strict       (sided unbounded)
                           #   2 = soft_ramp    (sided dir, symmetric magnitude)
                           #   3 = soft_plateau (sided dir, ramp+plateau magnitude)
                           #   4 = soft_gate    (sided dir, correct-side ramp only)
        f_contact,         # (3·n_nodes,)         float64  — output, pre-zeroed
    ):
        """
        Brute-force GPU node-face contact.  Replicates `pial_contact_force_3d`
        from contact.py one (face, node) pair per thread.

        `sided` selects the penalty form:
          0  Tallinen 2014 symmetric: penetration = h − |d_signed|,
             direction sign(d_signed) · n̂. `ref_side` is ignored.
          1  Sided extension: penetration = h − ref_side · d_signed,
             direction ref_side · n̂. See CLAUDE.md "Known Deviations".

        Numerical parity with the scipy CPU path is exact up to float-add
        reorder (atomic.add is not associative).
        """
        f_idx, i_idx = cuda.grid(2)
        n_face = pial_faces.shape[0]
        n_pial = pial_node_idx.shape[0]
        if f_idx >= n_face or i_idx >= n_pial:
            return
        if not allowed_pairs[i_idx, f_idx]:
            return

        # ---- Face vertices (deformed) ----
        fv0 = pial_faces[f_idx, 0]
        fv1 = pial_faces[f_idx, 1]
        fv2 = pial_faces[f_idx, 2]
        v0x = nodes[fv0, 0] + u_mat[fv0, 0]
        v0y = nodes[fv0, 1] + u_mat[fv0, 1]
        v0z = nodes[fv0, 2] + u_mat[fv0, 2]
        v1x = nodes[fv1, 0] + u_mat[fv1, 0]
        v1y = nodes[fv1, 1] + u_mat[fv1, 1]
        v1z = nodes[fv1, 2] + u_mat[fv1, 2]
        v2x = nodes[fv2, 0] + u_mat[fv2, 0]
        v2y = nodes[fv2, 1] + u_mat[fv2, 1]
        v2z = nodes[fv2, 2] + u_mat[fv2, 2]

        # ---- Edge vectors and unit normal ----
        e1x = v1x - v0x;  e1y = v1y - v0y;  e1z = v1z - v0z
        e2x = v2x - v0x;  e2y = v2y - v0y;  e2z = v2z - v0z
        nx  = e1y * e2z - e1z * e2y
        ny  = e1z * e2x - e1x * e2z
        nz  = e1x * e2y - e1y * e2x
        area_norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if area_norm < 1e-14:
            return
        inv_area = 1.0 / area_norm
        nhx = nx * inv_area
        nhy = ny * inv_area
        nhz = nz * inv_area

        # ---- Pial node (deformed) and penetration gate ----
        p = pial_node_idx[i_idx]
        px = nodes[p, 0] + u_mat[p, 0]
        py = nodes[p, 1] + u_mat[p, 1]
        pz = nodes[p, 2] + u_mat[p, 2]
        relx = px - v0x;  rely = py - v0y;  relz = pz - v0z
        d_signed = relx * nhx + rely * nhy + relz * nhz
        # sided mode:
        #   0 'off'          — Tallinen symmetric: penetration = h − |d|,
        #                      direction = sign(d_signed) · n̂.
        #   1 'strict'       — sided unbounded: penetration = h − ref_s·d,
        #                      direction = ref_s · n̂; wrong-side magnitude
        #                      grows linearly with crossing depth.
        #   2 'soft_ramp'    — sided direction, symmetric ramp magnitude:
        #                      penetration = h − |d| (same as 'off'),
        #                      direction = ref_s · n̂. Zero past |d|=h.
        #   3 'soft_plateau' — sided direction; ramp on correct side,
        #                      constant max on wrong side.
        #   4 'soft_gate'    — sided direction; ramp on correct side,
        #                      ZERO on wrong side. Force is discontinuous
        #                      at d_eff=0 (opt-in trade-off).
        if sided == 1:
            ref_s = float(ref_side[i_idx, f_idx])
            penetration = h - ref_s * d_signed
        elif sided == 2:
            ref_s = float(ref_side[i_idx, f_idx])
            penetration = h - (d_signed if d_signed >= 0.0 else -d_signed)
        elif sided == 3:
            ref_s = float(ref_side[i_idx, f_idx])
            d_eff = ref_s * d_signed
            if d_eff >= 0.0:
                penetration = h - d_eff   # correct side: triangular ramp
            else:
                penetration = h           # wrong side: plateau at max
        elif sided == 4:
            ref_s = float(ref_side[i_idx, f_idx])
            d_eff = ref_s * d_signed
            if d_eff >= 0.0:
                penetration = h - d_eff   # correct side: triangular ramp
            else:
                penetration = 0.0         # wrong side: no force
        else:
            ref_s = 1.0 if d_signed >= 0.0 else -1.0
            penetration = h - (d_signed if d_signed >= 0.0 else -d_signed)
        if penetration <= 0.0:
            return

        # ---- Foot point + barycentric in-triangle test ----
        foot_x = px - d_signed * nhx
        foot_y = py - d_signed * nhy
        foot_z = pz - d_signed * nhz
        rpx = foot_x - v0x;  rpy = foot_y - v0y;  rpz = foot_z - v0z
        d00 = e1x * e1x + e1y * e1y + e1z * e1z
        d01 = e1x * e2x + e1y * e2y + e1z * e2z
        d11 = e2x * e2x + e2y * e2y + e2z * e2z
        denom = d00 * d11 - d01 * d01
        if denom < 1e-30:
            return
        d0p = rpx * e1x + rpy * e1y + rpz * e1z
        d1p = rpx * e2x + rpy * e2y + rpz * e2z
        u_b = (d11 * d0p - d01 * d1p) / denom
        v_b = (d00 * d1p - d01 * d0p) / denom
        w_b = 1.0 - u_b - v_b
        if u_b < 0.0 or v_b < 0.0 or w_b < 0.0:
            return

        # ---- Sided penalty magnitude (extension of Tallinen) ----
        # Energy U = (c/h)·K·a²·penetration²  with penetration = h − ref_s·d_signed.
        # Force = −dU/dd · ref_s · n̂  =  (2c/h)·K·a²·penetration · ref_s · n̂.
        # sharp:  c = 4 → f_mag = 8·K·a²·penetration/h
        # smooth: c = 1 → f_mag = 2·K·a²·penetration/h
        if mode == 0:                              # 'sharp'
            f_mag = 8.0 * K_a2 * penetration / h
        else:                                       # 'smooth'
            f_mag = 2.0 * K_a2 * penetration / h

        # Direction: always toward the *reference* side (ref_s · n̂).
        Fx = f_mag * ref_s * nhx
        Fy = f_mag * ref_s * nhy
        Fz = f_mag * ref_s * nhz

        # ---- Atomic scatter: +F on contact node; bary-weighted −F on face ----
        cuda.atomic.add(f_contact, 3 * p + 0,  Fx)
        cuda.atomic.add(f_contact, 3 * p + 1,  Fy)
        cuda.atomic.add(f_contact, 3 * p + 2,  Fz)
        cuda.atomic.add(f_contact, 3 * fv0 + 0, -w_b * Fx)
        cuda.atomic.add(f_contact, 3 * fv0 + 1, -w_b * Fy)
        cuda.atomic.add(f_contact, 3 * fv0 + 2, -w_b * Fz)
        cuda.atomic.add(f_contact, 3 * fv1 + 0, -u_b * Fx)
        cuda.atomic.add(f_contact, 3 * fv1 + 1, -u_b * Fy)
        cuda.atomic.add(f_contact, 3 * fv1 + 2, -u_b * Fz)
        cuda.atomic.add(f_contact, 3 * fv2 + 0, -v_b * Fx)
        cuda.atomic.add(f_contact, 3 * fv2 + 1, -v_b * Fy)
        cuda.atomic.add(f_contact, 3 * fv2 + 2, -v_b * Fz)


    # -----------------------------------------------------------------------
    # Spatial-hash contact — hash kernel (1 thread per pial node)
    # -----------------------------------------------------------------------

    @cuda.jit
    def cell_hash_kernel(
        pial_node_idx,    # (n_pial,)        int32
        nodes,            # (n_nodes, 3)     float64 — reference
        u_mat,            # (n_nodes, 3)     float64 — displacement
        origin_x,         # scalar float64
        origin_y,         # scalar float64
        origin_z,         # scalar float64
        inv_c,            # scalar float64 — 1/cell_edge
        n_x,              # int32 — grid extent along x
        n_y,              # int32 — grid extent along y
        n_z,              # int32 — grid extent along z
        cell_ids,         # (n_pial,)        int32 — OUTPUT
    ):
        """
        Hash each pial node's deformed position into a flat 3-D grid cell.
        Cells outside [0, n_xyz) clamp to the grid border so every node
        gets a valid cell id — the query kernel does its own range checks.
        """
        i = cuda.grid(1)
        if i >= pial_node_idx.shape[0]:
            return
        p = pial_node_idx[i]
        x = nodes[p, 0] + u_mat[p, 0]
        y = nodes[p, 1] + u_mat[p, 1]
        z = nodes[p, 2] + u_mat[p, 2]

        ix = int(math.floor((x - origin_x) * inv_c))
        iy = int(math.floor((y - origin_y) * inv_c))
        iz = int(math.floor((z - origin_z) * inv_c))
        if ix < 0:        ix = 0
        elif ix >= n_x:   ix = n_x - 1
        if iy < 0:        iy = 0
        elif iy >= n_y:   iy = n_y - 1
        if iz < 0:        iz = 0
        elif iz >= n_z:   iz = n_z - 1

        cell_ids[i] = ix + iy * n_x + iz * n_x * n_y


    # -----------------------------------------------------------------------
    # Spatial-hash contact — query kernel (1 thread per face)
    # -----------------------------------------------------------------------

    @cuda.jit
    def pial_contact_hash_kernel(
        pial_node_idx,    # (n_pial,)            int32
        pial_faces,       # (n_face, 3)          int32
        allowed_pairs,    # (n_pial, n_face)     bool
        ref_side,         # (n_pial, n_face)     int8 — ±1 per pair
                          # (ignored when sided=0; pass length-1 dummy)
        sort_order,       # (n_pial,)            int64 — cp.argsort output
        cell_starts,      # (n_cells + 1,)       int32 — searchsorted output
        nodes,            # (n_nodes, 3)         float64 — reference
        u_mat,            # (n_nodes, 3)         float64 — displacement
        origin_x, origin_y, origin_z,  # scalars
        inv_c,            # scalar — 1/cell_edge
        n_x, n_y, n_z,    # int32 — grid extents
        h,                # scalar — Tallinen contact offset
        K_a2,             # scalar — K · a²
        mode,             # 0 = sharp, 1 = smooth
        sided,            # 0 = Tallinen symmetric, 1 = sided extension
        f_contact,        # (3·n_nodes,)         float64 — output, pre-zeroed
    ):
        """
        Spatial-hash query: visit only the cells overlapping the face's
        deformed bbox plus the contact offset h.  Replaces the all-pairs
        scan with O(face_bbox_cells × nodes_per_cell) tests.

        Geometry, force formula and atomic scatter match
        `pial_contact_kernel` byte-for-byte — only the candidate set
        comes from the hash grid instead of "all pial nodes."
        """
        f_idx = cuda.grid(1)
        n_face = pial_faces.shape[0]
        if f_idx >= n_face:
            return

        # ---- Face vertices (deformed) ----
        fv0 = pial_faces[f_idx, 0]
        fv1 = pial_faces[f_idx, 1]
        fv2 = pial_faces[f_idx, 2]
        v0x = nodes[fv0, 0] + u_mat[fv0, 0]
        v0y = nodes[fv0, 1] + u_mat[fv0, 1]
        v0z = nodes[fv0, 2] + u_mat[fv0, 2]
        v1x = nodes[fv1, 0] + u_mat[fv1, 0]
        v1y = nodes[fv1, 1] + u_mat[fv1, 1]
        v1z = nodes[fv1, 2] + u_mat[fv1, 2]
        v2x = nodes[fv2, 0] + u_mat[fv2, 0]
        v2y = nodes[fv2, 1] + u_mat[fv2, 1]
        v2z = nodes[fv2, 2] + u_mat[fv2, 2]

        # ---- Face geometry: edges, unit normal, bary solve coeffs ----
        e1x = v1x - v0x;  e1y = v1y - v0y;  e1z = v1z - v0z
        e2x = v2x - v0x;  e2y = v2y - v0y;  e2z = v2z - v0z
        nx  = e1y * e2z - e1z * e2y
        ny  = e1z * e2x - e1x * e2z
        nz  = e1x * e2y - e1y * e2x
        area_norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if area_norm < 1e-14:
            return
        inv_area = 1.0 / area_norm
        nhx = nx * inv_area
        nhy = ny * inv_area
        nhz = nz * inv_area
        d00 = e1x * e1x + e1y * e1y + e1z * e1z
        d01 = e1x * e2x + e1y * e2y + e1z * e2z
        d11 = e2x * e2x + e2y * e2y + e2z * e2z
        denom = d00 * d11 - d01 * d01
        if denom < 1e-30:
            return

        # ---- Face bbox in grid coords, padded by h ----
        bbox_min_x = v0x
        if v1x < bbox_min_x: bbox_min_x = v1x
        if v2x < bbox_min_x: bbox_min_x = v2x
        bbox_min_y = v0y
        if v1y < bbox_min_y: bbox_min_y = v1y
        if v2y < bbox_min_y: bbox_min_y = v2y
        bbox_min_z = v0z
        if v1z < bbox_min_z: bbox_min_z = v1z
        if v2z < bbox_min_z: bbox_min_z = v2z
        bbox_max_x = v0x
        if v1x > bbox_max_x: bbox_max_x = v1x
        if v2x > bbox_max_x: bbox_max_x = v2x
        bbox_max_y = v0y
        if v1y > bbox_max_y: bbox_max_y = v1y
        if v2y > bbox_max_y: bbox_max_y = v2y
        bbox_max_z = v0z
        if v1z > bbox_max_z: bbox_max_z = v1z
        if v2z > bbox_max_z: bbox_max_z = v2z

        cx_lo = int(math.floor((bbox_min_x - h - origin_x) * inv_c))
        cy_lo = int(math.floor((bbox_min_y - h - origin_y) * inv_c))
        cz_lo = int(math.floor((bbox_min_z - h - origin_z) * inv_c))
        cx_hi = int(math.floor((bbox_max_x + h - origin_x) * inv_c))
        cy_hi = int(math.floor((bbox_max_y + h - origin_y) * inv_c))
        cz_hi = int(math.floor((bbox_max_z + h - origin_z) * inv_c))
        if cx_lo < 0: cx_lo = 0
        if cy_lo < 0: cy_lo = 0
        if cz_lo < 0: cz_lo = 0
        if cx_hi >= n_x: cx_hi = n_x - 1
        if cy_hi >= n_y: cy_hi = n_y - 1
        if cz_hi >= n_z: cz_hi = n_z - 1

        # ---- Iterate cells in face bbox, then pial nodes in each cell ----
        nxy = n_x * n_y
        for cz in range(cz_lo, cz_hi + 1):
            for cy in range(cy_lo, cy_hi + 1):
                for cx in range(cx_lo, cx_hi + 1):
                    cell_id = cx + cy * n_x + cz * nxy
                    start = cell_starts[cell_id]
                    end   = cell_starts[cell_id + 1]
                    for k in range(start, end):
                        i_idx = sort_order[k]
                        if not allowed_pairs[i_idx, f_idx]:
                            continue
                        p = pial_node_idx[i_idx]
                        px = nodes[p, 0] + u_mat[p, 0]
                        py = nodes[p, 1] + u_mat[p, 1]
                        pz = nodes[p, 2] + u_mat[p, 2]
                        relx = px - v0x
                        rely = py - v0y
                        relz = pz - v0z
                        d_signed = relx * nhx + rely * nhy + relz * nhz
                        # See pial_contact_kernel for the five modes
                        # (0=off, 1=strict, 2=soft_ramp, 3=soft_plateau,
                        #  4=soft_gate).
                        if sided == 1:
                            ref_s = float(ref_side[i_idx, f_idx])
                            penetration = h - ref_s * d_signed
                        elif sided == 2:
                            ref_s = float(ref_side[i_idx, f_idx])
                            penetration = h - (d_signed if d_signed >= 0.0 else -d_signed)
                        elif sided == 3:
                            ref_s = float(ref_side[i_idx, f_idx])
                            d_eff = ref_s * d_signed
                            if d_eff >= 0.0:
                                penetration = h - d_eff
                            else:
                                penetration = h
                        elif sided == 4:
                            ref_s = float(ref_side[i_idx, f_idx])
                            d_eff = ref_s * d_signed
                            if d_eff >= 0.0:
                                penetration = h - d_eff
                            else:
                                penetration = 0.0
                        else:
                            ref_s = 1.0 if d_signed >= 0.0 else -1.0
                            penetration = h - (d_signed if d_signed >= 0.0 else -d_signed)
                        if penetration <= 0.0:
                            continue

                        foot_x = px - d_signed * nhx
                        foot_y = py - d_signed * nhy
                        foot_z = pz - d_signed * nhz
                        rpx = foot_x - v0x
                        rpy = foot_y - v0y
                        rpz = foot_z - v0z
                        d0p = rpx * e1x + rpy * e1y + rpz * e1z
                        d1p = rpx * e2x + rpy * e2y + rpz * e2z
                        u_b = (d11 * d0p - d01 * d1p) / denom
                        v_b = (d00 * d1p - d01 * d0p) / denom
                        w_b = 1.0 - u_b - v_b
                        if u_b < 0.0 or v_b < 0.0 or w_b < 0.0:
                            continue

                        # Sided penalty (see pial_contact_kernel for details).
                        # f = (2c/h)·K·a²·penetration · ref_s · n̂; sharp c=4, smooth c=1.
                        if mode == 0:
                            f_mag = 8.0 * K_a2 * penetration / h
                        else:
                            f_mag = 2.0 * K_a2 * penetration / h
                        Fx = f_mag * ref_s * nhx
                        Fy = f_mag * ref_s * nhy
                        Fz = f_mag * ref_s * nhz

                        cuda.atomic.add(f_contact, 3 * p + 0, Fx)
                        cuda.atomic.add(f_contact, 3 * p + 1, Fy)
                        cuda.atomic.add(f_contact, 3 * p + 2, Fz)
                        cuda.atomic.add(f_contact, 3 * fv0 + 0, -w_b * Fx)
                        cuda.atomic.add(f_contact, 3 * fv0 + 1, -w_b * Fy)
                        cuda.atomic.add(f_contact, 3 * fv0 + 2, -w_b * Fz)
                        cuda.atomic.add(f_contact, 3 * fv1 + 0, -u_b * Fx)
                        cuda.atomic.add(f_contact, 3 * fv1 + 1, -u_b * Fy)
                        cuda.atomic.add(f_contact, 3 * fv1 + 2, -u_b * Fz)
                        cuda.atomic.add(f_contact, 3 * fv2 + 0, -v_b * Fx)
                        cuda.atomic.add(f_contact, 3 * fv2 + 1, -v_b * Fy)
                        cuda.atomic.add(f_contact, 3 * fv2 + 2, -v_b * Fz)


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

        # Warm both material-model paths AND both vol_mode paths so
        # neither pays JIT cost at first use. Dummy BB buffers for the
        # vol_mode == 0 launches; real (length n_nodes / n_elems) buffers
        # for the BB pass-1 + pass-2 warm-up.
        p_node_d   = cp.zeros(1, dtype=cp.float64)
        J_cache_d  = cp.zeros(1, dtype=cp.float64)
        # vol_mode = 0 (default), tallinen
        residual_tet_gpu[blocks, threads](
            elems_t, u_mat_t, mu_f, lam_f, dN_t, vols_t, Fginv_t, 0,
            0, p_node_d, J_cache_d, R_all_t, ok_all_t)
        # vol_mode = 0, tallinen_invertible
        residual_tet_gpu[blocks, threads](
            elems_t, u_mat_t, mu_f, lam_f, dN_t, vols_t, Fginv_t, 1,
            0, p_node_d, J_cache_d, R_all_t, ok_all_t)
        scatter_tet_gpu[blocks, threads](R_all_t, dofs_t, R_g_t)

        # vol_mode = 1 (Bonet–Burton) — exercise pass-1 + pass-2 with real
        # buffers. Both material-model paths.
        p_num_t   = cp.zeros(n_nodes, dtype=cp.float64)
        J_cache_t = cp.zeros(n_elems, dtype=cp.float64)
        p_node_t  = cp.zeros(n_nodes, dtype=cp.float64)
        for model_int in (0, 1):
            p_num_t[:] = 0.0
            nodal_pressure_tet_gpu[blocks, threads](
                elems_t, u_mat_t, mu_f, lam_f, dN_t, vols_t, Fginv_t, model_int,
                J_cache_t, p_num_t, ok_all_t)
            residual_tet_gpu[blocks, threads](
                elems_t, u_mat_t, mu_f, lam_f, dN_t, vols_t, Fginv_t, model_int,
                1, p_node_t, J_cache_t, R_all_t, ok_all_t)

        # --- Warm-up pial_contact_kernel: 1 face, 1 pial node, identity allowed ---
        pial_idx_c   = cp.zeros(1, dtype=cp.int32)
        pial_faces_c = cp.zeros((1, 3), dtype=cp.int32)
        pial_faces_c[0, 1] = 1
        pial_faces_c[0, 2] = 2
        allowed_c   = cp.ones((1, 1), dtype=cp.bool_)
        ref_side_c  = cp.ones((1, 1), dtype=cp.int8)
        nodes_c     = cp.zeros((4, 3), dtype=cp.float64)
        nodes_c[1, 0] = 1.0
        nodes_c[2, 1] = 1.0
        nodes_c[3, 2] = 1.0
        u_mat_c     = cp.zeros((4, 3), dtype=cp.float64)
        f_contact_c = cp.zeros(12, dtype=cp.float64)
        pial_contact_kernel[(1, 1), (16, 16)](
            pial_idx_c, pial_faces_c, allowed_c, ref_side_c,
            nodes_c, u_mat_c, 1.0, 1.0, 0, 1, f_contact_c,
        )

        # --- Warm-up cell_hash_kernel + pial_contact_hash_kernel ---
        cell_ids_c    = cp.zeros(1, dtype=cp.int32)
        cell_hash_kernel[1, 32](
            pial_idx_c, nodes_c, u_mat_c,
            0.0, 0.0, 0.0, 1.0, 2, 2, 2, cell_ids_c,
        )
        sort_order_c  = cp.zeros(1, dtype=cp.int64)
        cell_starts_c = cp.zeros(9, dtype=cp.int32)   # n_cells+1 for 2³ grid
        pial_contact_hash_kernel[1, 32](
            pial_idx_c, pial_faces_c, allowed_c, ref_side_c,
            sort_order_c, cell_starts_c,
            nodes_c, u_mat_c,
            0.0, 0.0, 0.0, 1.0, 2, 2, 2,
            1.0, 1.0, 0, 1, f_contact_c,
        )
        cp.cuda.Stream.null.synchronize()

    warmup_gpu()
