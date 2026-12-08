"""
Nonlinear FEM solver: Newton-Raphson with incremental growth loading.

Performance
-----------
- dN_all, vols, normals: precomputed once from the reference mesh and reused
  across all Newton iterations and load steps.
- F_g_inv_all: precomputed once per load step (when g_field changes).
- min_jacobian: called before assembly in the line search; fully vectorised.

Adaptive stepping
-----------------
The load increment `dg` is adapted across steps via a persistent `dg_scale`
multiplier with asymmetric hysteresis: on step failure, `dg_scale` is halved
immediately; on `dg_recovery_K` consecutive easy successes, it doubles back
up (capped at 1). The global floor `dg_min` triggers `ERROR: step failed`
when crossed.
"""

import time
import signal as _signal
import numpy as np
from pypardiso import spsolve
from .fem import (assemble, assemble_residual, assemble_residual_cst,
                  min_jacobian, precompute_mesh_data, precompute_mesh_data_cst,
                  precompute_growth_inv, make_cst_buffers,
                  compute_strain_energy_cst)
from .growth import growth_factor_field
from .contact import (
    contact_penalty_force, apply_lateral_contact_projection,
    pial_contact_force_3d, precompute_ref_allowed_pairs, precompute_ref_side,
)


J_MIN_SAFE   = 0.1   # minimum det(F_e) allowed during line search
MAX_LS_ITER  = 12    # max backtracking halvings per Newton step


# Legacy contact-mode spellings → current names.
# Older Simulation checkpoints (and ad-hoc callers) used 'paper' / 'smoothed';
# both are accepted silently and translated at Simulation.__init__.
_LEGACY_CONTACT_MODES = {'paper': 'sharp', 'smoothed': 'smooth'}


def _decode_contact_sided(value):
    """Decode `contact_sided` from a stored .npz value.

    Old saves stored an int (0 = off, 1 = strict); new saves store a
    str ('off' | 'strict' | 'soft_ramp' | 'soft_plateau'). Normalise.

    `np.savez` wraps scalars in 0-d ndarrays; unwrap via `.item()` for
    string dtypes so the string-equality checks below see real Python
    strings, not the array's `repr`.
    """
    if hasattr(value, 'dtype'):
        if np.issubdtype(value.dtype, np.integer):
            return 'strict' if int(value) != 0 else 'off'
        if value.dtype.kind in ('U', 'S'):
            value = value.item()
    s = str(value)
    if s in ('off', 'strict', 'soft_ramp', 'soft_plateau', 'soft_gate'):
        return s
    # Defensive: very old (pre-flag) bool/int values that got cast.
    if s in ('True', '1'):
        return 'strict'
    if s in ('False', '0'):
        return 'off'
    raise ValueError(f"Unrecognised contact_sided value in checkpoint: {value!r}")


# Fast-interrupt mechanism for DR loops. The default Python signal
# handling can be delayed by 5–10s+ when CuPy/CUDA kernels are queued
# (especially in Jupyter). A custom SIGINT handler that just flips a
# flag, polled once per DR iteration, gives ≤1-iter acknowledgement.
_dr_interrupted = False


def _dr_sigint_handler(signum, frame):
    global _dr_interrupted
    _dr_interrupted = True


def apply_boundary_conditions(K, R: np.ndarray, fixed_dofs: np.ndarray):
    """
    Zero-displacement Dirichlet BCs on sparse K (stays in CSR throughout).

    Avoids the expensive tolil() conversion by operating on CSR data arrays
    directly. For a symmetric K:
      1. Zero fixed rows (CSR: slice K.data per row).
      2. Zero fixed columns (transpose, zero rows, transpose back — two
         cheap CSC<->CSR conversions instead of one expensive LIL).
      3. Set diagonal entries of fixed DOFs to 1 via K.setdiag().
    """
    R = R.copy()
    R[fixed_dofs] = 0.0

    K = K.tocsr()

    # Zero fixed rows (O(nnz_in_fixed_rows), fast for CSR)
    for dof in fixed_dofs:
        K.data[K.indptr[dof]:K.indptr[dof + 1]] = 0.0

    # Zero fixed columns: work on K^T (CSC view = CSR of transpose)
    Kt = K.T.tocsr()
    for dof in fixed_dofs:
        Kt.data[Kt.indptr[dof]:Kt.indptr[dof + 1]] = 0.0
    K = Kt.T.tocsr()

    # Set diagonal of fixed DOFs to 1
    diag = np.array(K.diagonal())
    diag[fixed_dofs] = 1.0
    K.setdiag(diag)

    return K, R



# Profiling accumulators (reset by reset_timers())
_timers: dict[str, float] = {}
_counts: dict[str, int] = {}


def reset_timers():
    """Reset profiling accumulators."""
    _timers.clear()
    _counts.clear()


def print_timers():
    """Print accumulated timing summary."""
    if not _timers:
        print("  (no profiling data)")
        return
    total = sum(_timers.values())
    print(f"  {'Component':<20}  {'Total (s)':>10}  {'Calls':>6}  {'Avg (ms)':>10}  {'%':>6}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*6}  {'-'*10}  {'-'*6}")
    for key, t in sorted(_timers.items(), key=lambda x: -x[1]):
        n = _counts[key]
        pct = 100 * t / total if total > 0 else 0
        print(f"  {key:<20}  {t:>10.3f}  {n:>6}  {1000*t/n:>10.2f}  {pct:>6.1f}%")
    print(f"  {'TOTAL':<20}  {total:>10.3f}")


def _tick(key: str, t0: float):
    dt = time.perf_counter() - t0
    _timers[key] = _timers.get(key, 0.0) + dt
    _counts[key] = _counts.get(key, 0) + 1


def newton_raphson(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    g_field: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    fixed_dofs: np.ndarray,
    dN_all: np.ndarray,
    vols: np.ndarray,
    normals: np.ndarray,
    F_g_inv_all: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 30,
    profile: bool = False,
) -> tuple[np.ndarray, bool]:
    """
    Newton-Raphson solve for equilibrium at fixed g_field.

    Returns (u_converged, success).
    Set profile=True to accumulate timing in _timers/_counts.
    """
    u = u.copy()
    res_norm_0 = None

    for iteration in range(max_iter):
        try:
            t0 = time.perf_counter()
            R, K = assemble(
                nodes, elements, u, g_field, mu_field, lam_field,
                dN_all=dN_all, vols=vols, F_g_inv_all=F_g_inv_all, normals=normals,
            )
            if profile: _tick("assemble", t0)
        except ValueError:
            return u, False

        t0 = time.perf_counter()
        K, R = apply_boundary_conditions(K, R, fixed_dofs)
        if profile: _tick("boundary_conds", t0)

        res_norm = np.linalg.norm(R)
        if not np.isfinite(res_norm):
            return u, False

        if res_norm_0 is None:
            res_norm_0 = res_norm if res_norm > 1e-14 else 1.0

        rel_res = res_norm / res_norm_0
        if rel_res < tol:
            print(f"    NR converged in {iteration} iterations (rel_res={rel_res:.2e})")
            return u, True

        t0 = time.perf_counter()
        du = spsolve(K, -R)
        if profile: _tick("spsolve", t0)

        if not np.all(np.isfinite(du)):
            return u, False

        # Line search
        alpha = 1.0
        for _ in range(MAX_LS_ITER):
            t0 = time.perf_counter()
            J_min = min_jacobian(
                nodes, elements, u + alpha * du, g_field,
                dN_all=dN_all, F_g_inv_all=F_g_inv_all, normals=normals,
            )
            if profile: _tick("line_search", t0)
            if J_min > J_MIN_SAFE:
                break
            alpha *= 0.5
        else:
            return u, False

        u = u + alpha * du

    print(f"    WARNING: NR did not converge (rel_res={rel_res:.2e})")
    return u, False


def _explicit_dr_gpu(
    nodes, elements, u, mu_field, lam_field, fixed_dofs,
    dN_all, vols_or_areas, F_g_inv_all,
    mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
    contact_x_boundary=0.0, contact_right_wall=False,
    pial_faces=None, contact_allowed=None, contact_ref_side=None,
    contact_mode='sharp', contact_algorithm='hash',
    contact_sided=False,
    material_model=0,
    vol_mode=0,
    fire=False,
    fire_dt_factor=10.0, fire_N_min=5, fire_f_inc=1.1,
    fire_f_dec=0.5, fire_alpha_0=0.1, fire_f_alpha=0.99,
    dt_factor=0.05,
    dr_abs_accept_tol=1e-3,
    mu_scale=1.0,
):
    """Dispatcher: choose the CST or tet GPU body by element-type."""
    try:
        import cupy  # noqa: F401  — just for the import-side-effect check
    except ImportError as e:
        raise RuntimeError(
            "device='gpu' requested but CuPy is not installed. "
            "Install with `uv add cupy-cuda12x` (CUDA 12.x) or "
            "`uv add cupy-cuda11x` (CUDA 11.x). "
            "Pass device='cpu' to run on CPU instead."
        ) from e
    if elements.shape[1] == 3:
        if material_model != 0:
            raise NotImplementedError(
                f"material_model={material_model} only supported on the 3D "
                "tet path (`tallinen_invertible` is a 3D extension per "
                "Tallinen 2016 NPhys SI; 2D CST uses paper-faithful Tallinen).")
        if vol_mode != 0:
            raise NotImplementedError(
                f"vol_mode={vol_mode} (Bonet–Burton) only supported on the 3D "
                "tet path. 2D CST is unaffected by the volumetric locking "
                "that BB targets.")
        return _explicit_dr_cst_gpu(
            nodes, elements, u, mu_field, lam_field, fixed_dofs,
            dN_all, vols_or_areas, F_g_inv_all,
            mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
            contact_x_boundary=contact_x_boundary, contact_right_wall=contact_right_wall,
            fire=fire,
            fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min, fire_f_inc=fire_f_inc,
            fire_f_dec=fire_f_dec, fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
            dt_factor=dt_factor,
            dr_abs_accept_tol=dr_abs_accept_tol,
            mu_scale=mu_scale,
        )
    if elements.shape[1] == 4:
        return _explicit_dr_tet_gpu(
            nodes, elements, u, mu_field, lam_field, fixed_dofs,
            dN_all, vols_or_areas, F_g_inv_all,
            mesh_spacing, K_bulk, tol, max_iter, profile, point_force,
            pial_node_idx=pial_node_idx, pial_faces=pial_faces,
            contact_allowed=contact_allowed, contact_ref_side=contact_ref_side,
            contact_mode=contact_mode,
            contact_algorithm=contact_algorithm,
            contact_sided=contact_sided,
            material_model=material_model,
            vol_mode=vol_mode,
            fire=fire,
            fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min, fire_f_inc=fire_f_inc,
            fire_f_dec=fire_f_dec, fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
            dt_factor=dt_factor,
            dr_abs_accept_tol=dr_abs_accept_tol,
            mu_scale=mu_scale,
        )
    raise ValueError(
        f"Unsupported element type: shape[1]={elements.shape[1]} (expected 3 or 4)")


def _explicit_dr_cst_gpu(
    nodes, elements, u, mu_field, lam_field, fixed_dofs,
    dN_all, areas, F_g_inv_all,
    mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
    contact_x_boundary=0.0, contact_right_wall=False,
    fire=False,
    fire_dt_factor=10.0, fire_N_min=5, fire_f_inc=1.1,
    fire_f_dec=0.5, fire_alpha_0=0.1, fire_f_alpha=0.99,
    dt_factor=0.05,
    dr_abs_accept_tol=1e-3,
    mu_scale=1.0,
):
    """
    GPU implementation of explicit DR for CST elements.

    All arrays live on GPU throughout the loop.  Only scalars (res_sq, ok flag)
    are transferred GPU→CPU per iteration.  Contact projection transfers only
    pial DOFs (~300 floats) when active.
    """
    import cupy as cp
    from .kernels_gpu import residual_cst_gpu, scatter_cst_gpu

    n_elems  = elements.shape[0]
    n_nodes  = nodes.shape[0]
    n_dof    = 2 * n_nodes

    # DR parameters (same as CPU path)
    a             = mesh_spacing
    dt            = dt_factor * a / np.sqrt(K_bulk)
    m             = a ** 2
    damping_coeff = 1.0 - 10.0 * dt
    force_coeff   = dt / m

    # Precompute DOF table (needed for scatter)
    from .kernels import precompute_dofs_cst
    elems_i32 = np.ascontiguousarray(elements, dtype=np.int32)
    dofs_cpu  = precompute_dofs_cst(elems_i32, n_nodes)

    # CUDA launch config
    threads = 256
    blocks  = (n_elems + threads - 1) // threads

    # ---- Transfer static arrays to GPU once ----
    _elems_gpu  = cp.asarray(elems_i32)
    _mu_gpu     = cp.asarray(np.ascontiguousarray(mu_field))
    _lam_gpu    = cp.asarray(np.ascontiguousarray(lam_field))
    _dN_gpu     = cp.asarray(np.ascontiguousarray(dN_all))
    _areas_gpu  = cp.asarray(np.ascontiguousarray(areas))
    _Fginv_gpu  = cp.asarray(np.ascontiguousarray(F_g_inv_all))
    _dofs_gpu   = cp.asarray(dofs_cpu)
    _fixed_gpu  = cp.asarray(fixed_dofs)

    # ---- Dynamic arrays — stay on GPU ----
    u_gpu      = cp.asarray(u.copy())
    v_gpu      = cp.zeros(n_dof, dtype=cp.float64)
    _R_all_gpu = cp.zeros((n_elems, 6), dtype=cp.float64)
    _R_g_gpu   = cp.zeros(n_dof, dtype=cp.float64)
    _ok_gpu    = cp.ones(n_elems, dtype=cp.bool_)
    u_mat_gpu  = u_gpu.reshape(n_nodes, 2)   # persistent view

    # Point force on GPU (if any)
    _pf_gpu = cp.asarray(point_force) if point_force is not None else None

    # Precompute pial x-DOF indices for cheap contact transfer (~150 floats)
    if pial_node_idx is not None:
        _pial_x_dofs     = np.array([2 * p for p in pial_node_idx], dtype=np.int32)
        _pial_x_dofs_gpu = cp.asarray(_pial_x_dofs)
        _u_pial_buf      = np.zeros(n_dof)   # reused buffer — avoids per-iter allocation

    # FIRE state (Bitzek et al. 2006)
    if fire:
        fire_dt_max   = fire_dt_factor * dt
        fire_alpha    = fire_alpha_0
        fire_n_steps  = 0
        fire_n_resets = 0

    res_norm_0 = None
    rel_res    = 1.0

    # Best-residual state tracking — return the closest-to-equilibrium state
    # on max_iter, not whatever iter happened to be last.
    best_res_sq = float('inf')
    best_u_gpu  = u_gpu.copy()
    best_iter   = 0

    # Install fast-interrupt handler so Ctrl-C is acknowledged within one
    # iteration (~2-3 ms) instead of the default 5-10s+ when CuPy kernels
    # are queued. Restored in the matching `finally`.
    global _dr_interrupted
    _dr_interrupted = False
    _old_sigint = _signal.signal(_signal.SIGINT, _dr_sigint_handler)
    try:
        for iteration in range(max_iter):
            if _dr_interrupted:
                raise KeyboardInterrupt(
                    f"DR (GPU) interrupted at iter {iteration} "
                    f"(rel_res={rel_res**0.5:.2e})"
                )
            # ---- Residual assembly on GPU ----
            if profile: t0 = time.perf_counter()
            _R_g_gpu[:] = 0.0
            _ok_gpu[:]  = True
            if profile: _tick("zero_buffers", t0)

            if profile: t0 = time.perf_counter()
            residual_cst_gpu[blocks, threads](
                _elems_gpu, u_mat_gpu, _mu_gpu, _lam_gpu,
                _dN_gpu, _areas_gpu, _Fginv_gpu, _R_all_gpu, _ok_gpu)
            if profile: _tick("kernel_residual", t0)

            if not bool(_ok_gpu.all()):
                n_inv = int((~_ok_gpu).sum())
                print(f"    DR (GPU CST) rejected at iter {iteration}: "
                      f"element inversion (det(F_e) <= 0) in {n_inv} element(s)")
                return cp.asnumpy(u_gpu), False

            if profile: t0 = time.perf_counter()
            scatter_cst_gpu[blocks, threads](_R_all_gpu, _dofs_gpu, _R_g_gpu)
            if profile: _tick("scatter", t0)

            # ---- Apply BCs ----
            if profile: t0 = time.perf_counter()
            _R_g_gpu[_fixed_gpu] = 0.0
            if profile: _tick("bc_apply", t0)

            # ---- Convergence check ----
            if profile: t0 = time.perf_counter()
            res_sq = float(cp.dot(_R_g_gpu, _R_g_gpu))
            if profile: _tick("norm", t0)

            if not np.isfinite(res_sq):
                print(f"    DR (GPU CST) rejected at iter {iteration}: "
                      f"residual went non-finite (NaN/Inf)")
                return cp.asnumpy(u_gpu), False

            if res_norm_0 is None:
                res_norm_0 = res_sq if res_sq > 1e-28 else 1.0

            rel_res = res_sq / res_norm_0

            if res_sq < best_res_sq:
                best_res_sq = res_sq
                cp.copyto(best_u_gpu, u_gpu)
                best_iter   = iteration

            if rel_res < tol * tol:
                if iteration > 0:
                    tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
                    print(f"    DR (GPU) converged in {iteration} iters "
                          f"(rel_res={rel_res**0.5:.2e}{tag})")
                return cp.asnumpy(u_gpu), True

            # ---- Velocity + position update on GPU ----
            if profile: t0 = time.perf_counter()
            f_gpu = -_R_g_gpu
            if _pf_gpu is not None:
                f_gpu = f_gpu + _pf_gpu
            f_gpu[_fixed_gpu] = 0.0

            # ---- Contact penalty (Tallinen: E_c = 4Ka²(h−d)²/h, h=a/3) ----
            if pial_node_idx is not None:
                if profile: t0_c = time.perf_counter()
                _u_pial_buf[_pial_x_dofs] = cp.asnumpy(u_gpu[_pial_x_dofs_gpu])
                f_c = contact_penalty_force(
                    pial_node_idx, nodes, _u_pial_buf, mesh_spacing, K_bulk,
                    x_boundary=contact_x_boundary, right_wall=contact_right_wall)
                f_gpu[_pial_x_dofs_gpu] += cp.asarray(f_c[_pial_x_dofs])
                if profile: _tick("contact", t0_c)

            if fire:
                # FIRE: Euler step, then mix v toward F direction
                v_gpu += force_coeff * f_gpu
                v_gpu[_fixed_gpu] = 0.0
                P = float(cp.dot(f_gpu, v_gpu))
                if P > 0:
                    v_norm = float(cp.dot(v_gpu, v_gpu)) ** 0.5
                    f_norm = float(cp.dot(f_gpu, f_gpu)) ** 0.5
                    if f_norm > 0:
                        v_gpu *= (1.0 - fire_alpha)
                        v_gpu += (fire_alpha * v_norm / f_norm) * f_gpu
                        v_gpu[_fixed_gpu] = 0.0
                    if fire_n_steps >= fire_N_min:
                        dt = min(dt * fire_f_inc, fire_dt_max)
                        force_coeff = dt / m
                        fire_alpha *= fire_f_alpha
                    fire_n_steps += 1
                else:
                    v_gpu[:] = 0.0
                    dt *= fire_f_dec
                    force_coeff = dt / m
                    fire_alpha = fire_alpha_0
                    fire_n_steps = 0
                    fire_n_resets += 1
            else:
                v_gpu *= damping_coeff
                v_gpu += force_coeff * f_gpu
                v_gpu[_fixed_gpu] = 0.0

            u_gpu += dt * v_gpu
            if profile: _tick("velocity_update", t0)

        tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
        # Report and return the best-residual state seen, not the final iter.
        # For 2D CST, typical force per DOF ~ μ·a; total RMS scale ~ √n_dof · μ·a.
        abs_res        = best_res_sq ** 0.5
        best_rel_res   = (best_res_sq / res_norm_0) if res_norm_0 else float('inf')
        elastic_scale  = (n_dof ** 0.5) * mu_scale * mesh_spacing
        abs_res_norm   = abs_res / elastic_scale if elastic_scale > 0 else float('inf')
        accepted       = abs_res_norm < dr_abs_accept_tol
        status         = "accepted" if accepted else "rejected (>= abs_accept_tol)"
        print(f"    WARNING: DR (GPU) max_iter={max_iter} reached "
              f"(rel_res={best_rel_res**0.5:.2e} abs_res_norm={abs_res_norm:.2e} "
              f"best_iter={best_iter}{tag}) [{status}]")
        return cp.asnumpy(best_u_gpu), accepted
    finally:
        _signal.signal(_signal.SIGINT, _old_sigint)


def _explicit_dr_tet_gpu(
    nodes, elements, u, mu_field, lam_field, fixed_dofs,
    dN_all, vols, F_g_inv_all,
    mesh_spacing, K_bulk, tol, max_iter, profile, point_force,
    pial_node_idx=None, pial_faces=None,
    contact_allowed=None, contact_ref_side=None,
    contact_mode='sharp', contact_algorithm='hash',
    contact_sided=False,
    material_model=0,
    vol_mode=0,
    fire=False,
    fire_dt_factor=10.0, fire_N_min=5, fire_f_inc=1.1,
    fire_f_dec=0.5, fire_alpha_0=0.1, fire_f_alpha=0.99,
    dt_factor=0.05,
    dr_abs_accept_tol=1e-3,
    mu_scale=1.0,
):
    """
    GPU implementation of explicit DR for linear tetrahedra (3D).

    Structural mirror of `_explicit_dr_cst_gpu` with the tet-specific changes:
        - 3 DOFs/node (u_mat is (n_nodes, 3); n_dof = 3 * n_nodes)
        - mass m = a**3 instead of a**2
        - residual buffer (n_elems, 12); dof table (n_elems, 12)
        - kernels: residual_tet_gpu, scatter_tet_gpu
        - 3D self-contact: pial DOFs are transferred GPU→CPU each iter, the
          node-face penalty is computed via scipy.cKDTree on CPU, and the
          resulting pial force component is added back to f_gpu. Same
          pattern as the 2D CST contact path.
    """
    import cupy as cp
    from .kernels_gpu import residual_tet_gpu, scatter_tet_gpu

    n_elems = elements.shape[0]
    n_nodes = nodes.shape[0]
    n_dof   = 3 * n_nodes

    # DR parameters
    a             = mesh_spacing
    dt            = dt_factor * a / np.sqrt(K_bulk)
    m             = a ** 3
    damping_coeff = 1.0 - 10.0 * dt
    force_coeff   = dt / m

    # Precompute DOF table
    from .kernels import precompute_dofs_tet
    elems_i32 = np.ascontiguousarray(elements, dtype=np.int32)
    dofs_cpu  = precompute_dofs_tet(elems_i32, n_nodes)

    # CUDA launch config
    threads = 256
    blocks  = (n_elems + threads - 1) // threads

    # ---- Transfer static arrays to GPU once ----
    _elems_gpu = cp.asarray(elems_i32)
    _mu_gpu    = cp.asarray(np.ascontiguousarray(mu_field))
    _lam_gpu   = cp.asarray(np.ascontiguousarray(lam_field))
    _dN_gpu    = cp.asarray(np.ascontiguousarray(dN_all))
    _vols_gpu  = cp.asarray(np.ascontiguousarray(vols))
    _Fginv_gpu = cp.asarray(np.ascontiguousarray(F_g_inv_all))
    _dofs_gpu  = cp.asarray(dofs_cpu)
    _fixed_gpu = cp.asarray(fixed_dofs)

    # ---- Dynamic arrays — stay on GPU ----
    u_gpu      = cp.asarray(u.copy())
    v_gpu      = cp.zeros(n_dof, dtype=cp.float64)
    _R_all_gpu = cp.zeros((n_elems, 12), dtype=cp.float64)
    _R_g_gpu   = cp.zeros(n_dof, dtype=cp.float64)
    _ok_gpu    = cp.ones(n_elems, dtype=cp.bool_)
    u_mat_gpu  = u_gpu.reshape(n_nodes, 3)        # persistent view

    _pf_gpu = cp.asarray(point_force) if point_force is not None else None

    # Bonet–Burton (vol_mode == 1) buffers.
    #   p_num   — atomic accumulator for Σ p_e·V_ref, zeroed each iter.
    #   p_den   — Σ V_ref over node star, mesh-only constant.
    #   J_cache — per-element J from Pass 1, reused by Pass 2.
    # Allocated even when vol_mode == 0 so kernel call sites can pass
    # dummies without branching; the dummy form is length-1.
    if vol_mode == 1:
        from .kernels_gpu import nodal_pressure_tet_gpu
        _p_num_gpu     = cp.zeros(n_nodes, dtype=cp.float64)
        _p_node_gpu    = cp.zeros(n_nodes, dtype=cp.float64)
        _J_cache_gpu   = cp.zeros(n_elems, dtype=cp.float64)
        # p_den is a function of the mesh alone — compute once, reuse.
        # For each element e, add vols_ref[e] to each of its 4 nodes.
        # Vectorised via cp.add.at (atomic on CPU; for GPU we do it via
        # cp.bincount which is the scatter-add idiom CuPy supports).
        _p_den_host = np.zeros(n_nodes, dtype=np.float64)
        elems_h     = np.ascontiguousarray(elements, dtype=np.int64)
        vols_h      = np.ascontiguousarray(vols, dtype=np.float64)
        for a in range(4):
            np.add.at(_p_den_host, elems_h[:, a], vols_h)
        if (_p_den_host <= 0.0).any():
            n_orphan = int((_p_den_host <= 0.0).sum())
            print(f"    Bonet–Burton WARNING: {n_orphan} orphan node(s) "
                  "(p_den = 0); their p_node will be forced to 0.")
        _p_den_gpu  = cp.asarray(_p_den_host)
        # Avoid division-by-zero at orphan nodes (in practice n_orphan=0).
        _p_den_safe = cp.where(_p_den_gpu > 0.0, _p_den_gpu, 1.0)
    else:
        _p_num_gpu   = cp.zeros(1, dtype=cp.float64)   # dummy
        _p_node_gpu  = cp.zeros(1, dtype=cp.float64)   # dummy
        _J_cache_gpu = cp.zeros(1, dtype=cp.float64)   # dummy

    # 3D pial self-contact — GPU-native (Tallinen p. 12671).  Reference data
    # (pial topology, allowed-pairs mask, ref node coords) is transferred
    # once to the GPU; the contact kernel runs each DR iter alongside
    # residual_tet_gpu — no CPU round-trip.
    # `contact_sided` may arrive as bool (legacy callers) or str
    # ('off' | 'strict' | 'soft_ramp' | 'soft_plateau'). Normalise.
    if isinstance(contact_sided, bool):
        contact_sided = 'strict' if contact_sided else 'off'
    _SIDED_OPTS = ('off', 'strict', 'soft_ramp', 'soft_plateau', 'soft_gate')
    if contact_sided not in _SIDED_OPTS:
        raise ValueError(
            f"contact_sided must be one of {_SIDED_OPTS}; got {contact_sided!r}")
    _contact_active = (
        pial_node_idx is not None
        and pial_faces is not None
        and contact_allowed is not None
        and (contact_ref_side is not None or contact_sided == 'off')
    )
    if _contact_active:
        from .kernels_gpu import (
            pial_contact_kernel, cell_hash_kernel, pial_contact_hash_kernel,
        )
        _pial_idx_gpu    = cp.asarray(np.ascontiguousarray(pial_node_idx, dtype=np.int32))
        _pial_faces_gpu  = cp.asarray(np.ascontiguousarray(pial_faces, dtype=np.int32))
        _allowed_gpu     = cp.asarray(np.ascontiguousarray(contact_allowed))
        # 'strict' / 'soft' use the full ref_side mask; 'off' (Tallinen
        # symmetric) just needs a length-1 dummy that the kernel won't read.
        if contact_sided != 'off':
            _ref_side_gpu = cp.asarray(np.ascontiguousarray(contact_ref_side, dtype=np.int8))
        else:
            _ref_side_gpu = cp.zeros((1, 1), dtype=cp.int8)
        _nodes_gpu_ref   = cp.asarray(np.ascontiguousarray(nodes))
        _f_contact_gpu   = cp.zeros(n_dof, dtype=cp.float64)
        _h_contact       = float(mesh_spacing) / 3.0  # Tallinen 3D: h = a/3
        _K_a2_contact    = float(K_bulk) * float(mesh_spacing) ** 2
        _mode_int        = 0 if contact_mode == 'sharp' else 1
        # Kernel int code:
        #   0 off, 1 strict, 2 soft_ramp, 3 soft_plateau, 4 soft_gate.
        _sided_int       = {'off': 0, 'strict': 1,
                            'soft_ramp': 2, 'soft_plateau': 3,
                            'soft_gate': 4}[contact_sided]
        # Brute-force kernel launch config (used by 'brute' fallback)
        _ct_threads      = (16, 16)
        _ct_blocks       = (
            (pial_faces.shape[0]    + _ct_threads[0] - 1) // _ct_threads[0],
            (pial_node_idx.shape[0] + _ct_threads[1] - 1) // _ct_threads[1],
        )
        # Spatial-hash buffers (allocated up-front; size fixed by reference bbox)
        if contact_algorithm == 'hash':
            n_pial = int(pial_node_idx.shape[0])
            n_face = int(pial_faces.shape[0])
            # Reference-frame bbox of the pial nodes; grow margin generously
            # so the deformed bbox stays inside the grid even as α grows.
            _pial_ref       = nodes[pial_node_idx]
            _bbox_lo_ref    = _pial_ref.min(axis=0)
            _bbox_hi_ref    = _pial_ref.max(axis=0)
            _bbox_span      = _bbox_hi_ref - _bbox_lo_ref
            _grid_margin    = 0.5 * _bbox_span.max() + 10.0 * mesh_spacing
            _grid_origin    = _bbox_lo_ref - _grid_margin
            _grid_extent    = _bbox_hi_ref + _grid_margin - _grid_origin
            _inv_c          = 1.0 / mesh_spacing
            _n_xyz          = np.maximum(
                np.ceil(_grid_extent / mesh_spacing).astype(np.int64), 1)
            n_cells_total   = int(_n_xyz[0] * _n_xyz[1] * _n_xyz[2])
            _origin_x       = float(_grid_origin[0])
            _origin_y       = float(_grid_origin[1])
            _origin_z       = float(_grid_origin[2])
            _n_x, _n_y, _n_z = int(_n_xyz[0]), int(_n_xyz[1]), int(_n_xyz[2])
            _cell_ids_gpu    = cp.empty(n_pial, dtype=cp.int32)
            _cell_ids_range  = cp.arange(n_cells_total + 1, dtype=cp.int32)
            _hash_threads    = 128
            _hash_blocks     = (n_pial + _hash_threads - 1) // _hash_threads
            _hashq_threads   = 128
            _hashq_blocks    = (n_face + _hashq_threads - 1) // _hashq_threads

    # FIRE state
    if fire:
        fire_dt_max   = fire_dt_factor * dt
        fire_alpha    = fire_alpha_0
        fire_n_steps  = 0
        fire_n_resets = 0

    res_norm_0 = None
    rel_res    = 1.0

    # Tallinen-invertible: track whether we've already printed the
    # first-inversion line this DR call (single line per invocation,
    # not per iteration). False until the first iter with n_inv > 0.
    _tinv_first_announced = False

    # Best-residual state tracking — return the closest-to-equilibrium state
    # on max_iter, not whatever iter happened to be last. Trajectory isn't
    # monotonic (FIRE n_resets cause bumps), so the last iter is often not
    # the best. `best_n_inv` records the inverted-element count at the
    # kept snapshot — tells you whether the state being advanced is
    # clean (0) or carrying transient inversions.
    best_res_sq = float('inf')
    best_u_gpu  = u_gpu.copy()
    best_iter   = 0
    best_n_inv  = 0

    def _fallback_to_best(reason: str, iteration: int):
        """Early-abort fallback: return `best_u_gpu` (not the current
        possibly-NaN/inverted `u_gpu`), applying the same acceptance
        test as the `max_iter` exit path. Caller returns the result.

        Reads `best_res_sq`, `best_iter`, `best_u_gpu`, `best_n_inv`
        and `material_model` from the enclosing function scope.
        """
        abs_res       = best_res_sq ** 0.5
        elastic_scale = (n_dof ** 0.5) * mu_scale * mesh_spacing ** 2
        abs_res_norm  = (abs_res / elastic_scale
                         if elastic_scale > 0 else float('inf'))
        accepted      = abs_res_norm < dr_abs_accept_tol
        status        = "accepted" if accepted else "rejected (>= abs_accept_tol)"
        inv_tag       = (f" best_n_inv={best_n_inv}"
                         if material_model == 1 else "")
        print(f"    DR (GPU tet) {reason} at iter {iteration} — "
              f"falling back to best_iter={best_iter} "
              f"(abs_res_norm={abs_res_norm:.2e}{inv_tag}) [{status}]")
        return cp.asnumpy(best_u_gpu), accepted

    global _dr_interrupted
    _dr_interrupted = False
    _old_sigint = _signal.signal(_signal.SIGINT, _dr_sigint_handler)
    try:
        for iteration in range(max_iter):
            if _dr_interrupted:
                raise KeyboardInterrupt(
                    f"DR (GPU tet) interrupted at iter {iteration} "
                    f"(rel_res={rel_res**0.5:.2e})"
                )

            # Residual assembly
            if profile: t0 = time.perf_counter()
            _R_g_gpu[:] = 0.0
            _ok_gpu[:]  = True
            if profile: _tick("zero_buffers", t0)

            # Bonet–Burton Pass 1 + reduction (only when vol_mode == 1).
            # Pass 1 fills J_cache and atomic-scatters p_e·V_ref to p_num.
            # Reduction: p_node = p_num / p_den.
            if vol_mode == 1:
                if profile: t0 = time.perf_counter()
                _p_num_gpu[:] = 0.0
                nodal_pressure_tet_gpu[blocks, threads](
                    _elems_gpu, u_mat_gpu, _mu_gpu, _lam_gpu,
                    _dN_gpu, _vols_gpu, _Fginv_gpu, int(material_model),
                    _J_cache_gpu, _p_num_gpu, _ok_gpu)
                if profile: _tick("bb_pass1", t0)

                # Gate Pass 2 on the same inversion-handling logic Pass 1
                # uses — for tallinen, even one J ≤ 0 means reject the
                # step; for tallinen_invertible the warning fires but
                # we still want Pass 2 to run.
                if not bool(_ok_gpu.all()) and material_model != 1:
                    n_inv = int((~_ok_gpu).sum())
                    return _fallback_to_best(f"inv ({n_inv}) [BB pass1]",
                                             iteration)

                if profile: t0 = time.perf_counter()
                cp.divide(_p_num_gpu, _p_den_safe, out=_p_node_gpu)
                if profile: _tick("bb_reduce", t0)

            if profile: t0 = time.perf_counter()
            residual_tet_gpu[blocks, threads](
                _elems_gpu, u_mat_gpu, _mu_gpu, _lam_gpu,
                _dN_gpu, _vols_gpu, _Fginv_gpu, int(material_model),
                int(vol_mode), _p_node_gpu, _J_cache_gpu,
                _R_all_gpu, _ok_gpu)
            if profile: _tick("kernel_residual", t0)

            # Inversion count this iter (0 when all elements are healthy).
            # Always computed so it can be recorded into `best_n_inv` if
            # this iter wins the best-residual check below.
            if not bool(_ok_gpu.all()):
                n_inv = int((~_ok_gpu).sum())
                if material_model == 1:
                    # tallinen_invertible: ok=False is a warning, not an
                    # abort. Print one line per DR call on first appearance;
                    # the meaningful count (at the kept iter) is reported
                    # in the end-of-loop summary as `best_n_inv`.
                    if not _tinv_first_announced:
                        print(f"    Tallinen-inv: first J<=0 element appears "
                              f"at iter {iteration} (n_inv={n_inv})")
                        _tinv_first_announced = True
                else:
                    return _fallback_to_best(f"inv ({n_inv})", iteration)
            else:
                n_inv = 0

            if profile: t0 = time.perf_counter()
            scatter_tet_gpu[blocks, threads](_R_all_gpu, _dofs_gpu, _R_g_gpu)
            if profile: _tick("scatter", t0)

            # BCs
            if profile: t0 = time.perf_counter()
            _R_g_gpu[_fixed_gpu] = 0.0
            if profile: _tick("bc_apply", t0)

            # Convergence check
            if profile: t0 = time.perf_counter()
            res_sq = float(cp.dot(_R_g_gpu, _R_g_gpu))
            if profile: _tick("norm", t0)

            if not np.isfinite(res_sq):
                return _fallback_to_best("NaN", iteration)

            if res_norm_0 is None:
                res_norm_0 = res_sq if res_sq > 1e-28 else 1.0

            rel_res = res_sq / res_norm_0

            if res_sq < best_res_sq:
                best_res_sq = res_sq
                cp.copyto(best_u_gpu, u_gpu)
                best_iter   = iteration
                best_n_inv  = n_inv

            if rel_res < tol * tol:
                if iteration > 0:
                    tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
                    inv_tag = f" n_inv={n_inv}" if material_model == 1 else ""
                    print(f"    DR (GPU tet) converged in {iteration} iters "
                          f"(rel_res={rel_res**0.5:.2e}{tag}{inv_tag})")
                return cp.asnumpy(u_gpu), True

            # Velocity + position update
            if profile: t0 = time.perf_counter()
            f_gpu = -_R_g_gpu
            if _pf_gpu is not None:
                f_gpu = f_gpu + _pf_gpu
            f_gpu[_fixed_gpu] = 0.0

            # 3D pial self-contact (Tallinen p. 12671) — fully on GPU.
            if _contact_active:
                if profile: t0_c = time.perf_counter()
                _f_contact_gpu[:] = 0.0
                if contact_algorithm == 'hash':
                    # 1. hash pial nodes into cells (deformed positions)
                    cell_hash_kernel[_hash_blocks, _hash_threads](
                        _pial_idx_gpu, _nodes_gpu_ref, u_mat_gpu,
                        _origin_x, _origin_y, _origin_z, _inv_c,
                        _n_x, _n_y, _n_z, _cell_ids_gpu,
                    )
                    # 2. sort + searchsorted → per-cell start offsets
                    _sort_order  = cp.argsort(_cell_ids_gpu)
                    _sorted_ids  = _cell_ids_gpu[_sort_order]
                    _cell_starts = cp.searchsorted(
                        _sorted_ids, _cell_ids_range).astype(cp.int32)
                    # 3. query kernel: 1 thread / face
                    pial_contact_hash_kernel[_hashq_blocks, _hashq_threads](
                        _pial_idx_gpu, _pial_faces_gpu, _allowed_gpu, _ref_side_gpu,
                        _sort_order, _cell_starts,
                        _nodes_gpu_ref, u_mat_gpu,
                        _origin_x, _origin_y, _origin_z, _inv_c,
                        _n_x, _n_y, _n_z,
                        _h_contact, _K_a2_contact, _mode_int, _sided_int,
                        _f_contact_gpu,
                    )
                else:   # 'brute' — all-pairs scan
                    pial_contact_kernel[_ct_blocks, _ct_threads](
                        _pial_idx_gpu, _pial_faces_gpu, _allowed_gpu, _ref_side_gpu,
                        _nodes_gpu_ref, u_mat_gpu,
                        _h_contact, _K_a2_contact, _mode_int, _sided_int,
                        _f_contact_gpu,
                    )
                f_gpu += _f_contact_gpu          # in-place; avoids alloc
                f_gpu[_fixed_gpu] = 0.0
                if profile: _tick("contact", t0_c)

            if fire:
                v_gpu += force_coeff * f_gpu
                v_gpu[_fixed_gpu] = 0.0
                P = float(cp.dot(f_gpu, v_gpu))
                if P > 0:
                    v_norm = float(cp.dot(v_gpu, v_gpu)) ** 0.5
                    f_norm = float(cp.dot(f_gpu, f_gpu)) ** 0.5
                    if f_norm > 0:
                        v_gpu *= (1.0 - fire_alpha)
                        v_gpu += (fire_alpha * v_norm / f_norm) * f_gpu
                        v_gpu[_fixed_gpu] = 0.0
                    if fire_n_steps >= fire_N_min:
                        dt = min(dt * fire_f_inc, fire_dt_max)
                        force_coeff = dt / m
                        fire_alpha *= fire_f_alpha
                    fire_n_steps += 1
                else:
                    v_gpu[:] = 0.0
                    dt *= fire_f_dec
                    force_coeff = dt / m
                    fire_alpha = fire_alpha_0
                    fire_n_steps = 0
                    fire_n_resets += 1
            else:
                v_gpu *= damping_coeff
                v_gpu += force_coeff * f_gpu
                v_gpu[_fixed_gpu] = 0.0

            u_gpu += dt * v_gpu
            if profile: _tick("velocity_update", t0)

        tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
        # Report and return the best-residual state seen, not the final iter.
        # For 3D tet, typical force per DOF ~ μ·a²; total RMS scale ~ √n_dof · μ·a².
        abs_res        = best_res_sq ** 0.5
        best_rel_res   = (best_res_sq / res_norm_0) if res_norm_0 else float('inf')
        elastic_scale  = (n_dof ** 0.5) * mu_scale * mesh_spacing ** 2
        abs_res_norm   = abs_res / elastic_scale if elastic_scale > 0 else float('inf')
        accepted       = abs_res_norm < dr_abs_accept_tol
        status         = "accepted" if accepted else "rejected (>= abs_accept_tol)"
        # Only annotate `best_n_inv` for tallinen_invertible runs — it's
        # always 0 under tallinen and would be noise.
        inv_tag = f" best_n_inv={best_n_inv}" if material_model == 1 else ""
        print(f"    WARNING: DR (GPU tet) max_iter={max_iter} reached "
              f"(rel_res={best_rel_res**0.5:.2e} abs_res_norm={abs_res_norm:.2e} "
              f"best_iter={best_iter}{tag}{inv_tag}) [{status}]")
        return cp.asnumpy(best_u_gpu), accepted
    finally:
        _signal.signal(_signal.SIGINT, _old_sigint)


def explicit_dr(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    fixed_dofs: np.ndarray,
    dN_all: np.ndarray,
    vols_or_areas: np.ndarray,
    F_g_inv_all: np.ndarray,
    mesh_spacing: float,
    K_bulk: float,
    tol: float = 1e-4,
    max_iter: int = 5000,
    profile: bool = False,
    point_force: np.ndarray | None = None,
    pial_node_idx: np.ndarray | None = None,
    device: str = 'cpu',
    contact_x_boundary: float = 0.0,
    contact_right_wall: bool = False,
    pial_faces: np.ndarray | None = None,
    contact_allowed: np.ndarray | None = None,
    contact_ref_side: np.ndarray | None = None,
    contact_mode: str = 'sharp',
    contact_algorithm: str = 'hash',
    contact_sided: bool = False,
    material_model='tallinen',
    volumetric_smoothing: str = 'none',
    fire: bool = False,
    fire_dt_factor: float = 10.0,
    fire_N_min: int = 5,
    fire_f_inc: float = 1.1,
    fire_f_dec: float = 0.5,
    fire_alpha_0: float = 0.1,
    fire_f_alpha: float = 0.99,
    dt_factor: float = 0.05,
    dr_abs_accept_tol: float = 1e-3,
    mu_scale: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """
    Explicit dynamic relaxation solver — Tallinen Eqs. 6–7.

    Update rule (Tallinen Materials and Methods):
        v(t+Δt) = v(t) + [f(t) - γ·v(t)] / m · Δt
        x(t+Δt) = x(t) + v(t+Δt) · Δt

    Parameters derived from mesh and material (not tuned by hand):
        Δt = 0.05 · a / sqrt(K)      stable time step
        m  = a³  (3D tet) or a²  (2D CST)   nodal mass
        γ  = 10 · m                   viscous damping (Tallinen: γ=10m)

    Expanding: v_new = (1 - 10·Δt)·v + (Δt/m)·f

    Element type detected automatically:
      - elements.shape[1] == 3  → 2D CST, 2 DOFs/node, m = a²
      - elements.shape[1] == 4  → 3D tet slab, 3 DOFs/node, m = a³

    Self-contact (Tallinen): after each position update, pial nodes with
    x_deformed < 0 are projected back to x=0 and their x-velocity zeroed.

    Parameters
    ----------
    mesh_spacing : characteristic element size a (e.g. T/nx for rect mesh)
    K_bulk       : bulk modulus K (sets stable time step scale)
    point_force  : (n_dof,) optional external force at every iteration
    pial_node_idx: pial node indices for lateral contact projection
    device       : 'cpu' (default) or 'gpu'. GPU path requires CuPy and CUDA,
                   is only supported for CST elements, and gives ~7–10× speedup.

    Returns
    -------
    (u_converged, success)
    """
    is_cst = (elements.shape[1] == 3)

    # Normalise material_model identifier to its int code for the kernel.
    from .material import material_model_int
    material_model_code = material_model_int(material_model)

    # Normalise volumetric_smoothing identifier to an int code:
    #   'none'         → 0  (per-element pressure, default)
    #   'bonet_burton' → 1  (BB-1998 averaged nodal pressure)
    _vol_map = {'none': 0, 'bonet_burton': 1}
    if isinstance(volumetric_smoothing, (int, np.integer)):
        vol_mode_code = int(volumetric_smoothing)
        if vol_mode_code not in (0, 1):
            raise ValueError(f"Unknown vol_mode code: {vol_mode_code}")
    else:
        key = str(volumetric_smoothing).lower()
        if key not in _vol_map:
            raise ValueError(
                f"Unknown volumetric_smoothing {volumetric_smoothing!r}; "
                f"expected one of {sorted(_vol_map)}.")
        vol_mode_code = _vol_map[key]

    # Dispatch to GPU path early — avoids duplicating the parameter setup below
    if device == 'gpu':
        return _explicit_dr_gpu(
            nodes, elements, u, mu_field, lam_field, fixed_dofs,
            dN_all, vols_or_areas, F_g_inv_all,
            mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
            contact_x_boundary=contact_x_boundary, contact_right_wall=contact_right_wall,
            pial_faces=pial_faces, contact_allowed=contact_allowed,
            contact_ref_side=contact_ref_side,
            contact_mode=contact_mode, contact_algorithm=contact_algorithm,
            contact_sided=contact_sided,
            material_model=material_model_code,
            vol_mode=vol_mode_code,
            fire=fire,
            fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min, fire_f_inc=fire_f_inc,
            fire_f_dec=fire_f_dec, fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
            dt_factor=dt_factor,
            dr_abs_accept_tol=dr_abs_accept_tol,
            mu_scale=mu_scale,
        )
    # CPU path uses Numba kernels (kernels.py) which are still Tallinen-only
    # and have no Bonet–Burton support.
    if material_model_code != 0:
        raise NotImplementedError(
            f"material_model={material_model!r} only supported on the GPU "
            "path. Pass device='gpu' or material_model='tallinen'.")
    if vol_mode_code != 0:
        raise NotImplementedError(
            f"volumetric_smoothing={volumetric_smoothing!r} only supported "
            "on the GPU tet path. Pass device='gpu' or "
            "volumetric_smoothing='none'.")
    dof_per_node = 2 if is_cst else 3

    # Physics-derived DR parameters (Tallinen Eqs. 6–7)
    a   = mesh_spacing
    dt  = dt_factor * a / np.sqrt(K_bulk)
    m   = a**2 if is_cst else a**3
    damping_coeff = 1.0 - 10.0 * dt
    force_coeff   = dt / m

    u = u.copy()
    v = np.zeros_like(u)
    f_total = np.empty_like(u)
    res_norm_0 = None
    rel_res = 1.0

    # Best-residual state tracking — return the closest-to-equilibrium state
    # on max_iter, not whatever iter happened to be last.
    best_res_sq = float('inf')
    best_u      = u.copy()
    best_iter   = 0

    # FIRE state (Bitzek et al. 2006)
    if fire:
        fire_dt_max   = fire_dt_factor * dt
        fire_alpha    = fire_alpha_0
        fire_n_steps  = 0
        fire_n_resets = 0

    # Pre-allocate assembly buffers and pre-convert static arrays once
    if is_cst:
        from .kernels import residual_cst_fast, scatter_cst
        _bufs = make_cst_buffers(
            len(elements), nodes.shape[0], elements,
            mu_field=mu_field, lam_field=lam_field,
            dN_all=dN_all, areas=vols_or_areas,
        )
        _elems   = _bufs['elements']
        _mu      = _bufs['mu']
        _lam     = _bufs['lam']
        _dN      = _bufs['dN']
        _areas   = _bufs['areas']
        _Fginv   = np.ascontiguousarray(F_g_inv_all)   # changes each load step
        _R_all   = _bufs['R_all']
        _dofs    = _bufs['dofs_all']
        _ok      = _bufs['ok_all']
        _R_g     = _bufs['R_global']
        _n_nodes = nodes.shape[0]
        # Persistent 2D view of u — avoids creating a new ndarray object each iter
        _u_mat   = u.reshape(_n_nodes, 2)
    else:
        _bufs = None

    # Install fast-interrupt handler so Ctrl-C is acknowledged within one
    # iteration. Restored in the matching `finally`.
    global _dr_interrupted
    _dr_interrupted = False
    _old_sigint = _signal.signal(_signal.SIGINT, _dr_sigint_handler)
    try:
        for iteration in range(max_iter):
            if _dr_interrupted:
                raise KeyboardInterrupt(
                    f"DR interrupted at iter {iteration} "
                    f"(rel_res={rel_res**0.5:.2e})"
                )
            try:
                if is_cst:
                    # Hot path: call Numba kernels directly — no Python allocation overhead
                    # _u_mat is a view of u; u is modified in-place so view stays valid
                    if profile: t0 = time.perf_counter()
                    _R_g[:] = 0.0
                    _ok[:] = True
                    if profile: _tick("zero_buffers", t0)

                    t0 = time.perf_counter()
                    residual_cst_fast(_elems, _u_mat, _mu, _lam, _dN, _areas, _Fginv,
                                      _R_all, _dofs, _ok)
                    if profile: _tick("kernel_residual", t0)

                    if not _ok.all():
                        n_inv = int((~_ok).sum())
                        print(f"    DR (CPU CST) rejected at iter {iteration}: "
                              f"element inversion (det(F_e) <= 0) in {n_inv} element(s)")
                        return u, False

                    if profile: t0 = time.perf_counter()
                    scatter_cst(_R_all, _dofs, _R_g)
                    if profile: _tick("scatter", t0)

                    R = _R_g
                else:
                    t0 = time.perf_counter()
                    R = assemble_residual(
                        nodes, elements, u, mu_field, lam_field,
                        dN_all=dN_all, vols=vols_or_areas, F_g_inv_all=F_g_inv_all,
                    )
                    if profile: _tick("assemble_R", t0)
            except ValueError as _err:
                print(f"    DR (CPU) rejected at iter {iteration}: "
                      f"assemble raised ValueError ({_err})")
                return u, False

            # Apply BCs: zero force at fixed DOFs
            if profile: t0 = time.perf_counter()
            R[fixed_dofs] = 0.0
            if profile: _tick("bc_apply", t0)

            # Use dot product instead of linalg.norm — avoids sqrt and is ~8x faster
            if profile: t0 = time.perf_counter()
            res_sq = np.dot(R, R)
            if profile: _tick("norm", t0)

            if not np.isfinite(res_sq):
                print(f"    DR (CPU) rejected at iter {iteration}: "
                      f"residual went non-finite (NaN/Inf)")
                return u, False

            if res_norm_0 is None:
                res_norm_0 = res_sq if res_sq > 1e-28 else 1.0

            rel_res = res_sq / res_norm_0   # compare squared norms — same convergence criterion

            if res_sq < best_res_sq:
                best_res_sq = res_sq
                np.copyto(best_u, u)
                best_iter   = iteration

            if rel_res < tol * tol:
                if iteration > 0:
                    tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
                    print(f"    DR converged in {iteration} iters (rel_res={rel_res**0.5:.2e}{tag})")
                return u, True

            # Velocity + position update
            if profile: t0 = time.perf_counter()
            np.multiply(-1.0, R, out=f_total)
            if point_force is not None:
                f_total += point_force
            f_total[fixed_dofs] = 0.0

            # Contact penalty: 2D uses Tallinen's wall projection;
            # 3D uses node-face penalty (Tallinen 2014, p. 12671).
            if pial_node_idx is not None:
                if profile: t0_c = time.perf_counter()
                if is_cst:
                    f_total += contact_penalty_force(
                        pial_node_idx, nodes, u, mesh_spacing, K_bulk,
                        x_boundary=contact_x_boundary, right_wall=contact_right_wall)
                elif pial_faces is not None and contact_allowed is not None \
                        and (contact_ref_side is not None or not contact_sided):
                    f_total += pial_contact_force_3d(
                        pial_node_idx, pial_faces, contact_allowed,
                        contact_ref_side,
                        nodes, u, mesh_spacing, K_bulk,
                        mode=contact_mode, sided=contact_sided)
                if profile: _tick("contact", t0_c)

            if fire:
                # FIRE: Euler step, then mix v toward F direction
                v += force_coeff * f_total
                v[fixed_dofs] = 0.0
                P = np.dot(f_total, v)
                if P > 0:
                    v_norm = np.dot(v, v) ** 0.5
                    f_norm = np.dot(f_total, f_total) ** 0.5
                    if f_norm > 0:
                        v *= (1.0 - fire_alpha)
                        v += (fire_alpha * v_norm / f_norm) * f_total
                        v[fixed_dofs] = 0.0
                    if fire_n_steps >= fire_N_min:
                        dt = min(dt * fire_f_inc, fire_dt_max)
                        force_coeff = dt / m
                        fire_alpha *= fire_f_alpha
                    fire_n_steps += 1
                else:
                    v[:] = 0.0
                    dt *= fire_f_dec
                    force_coeff = dt / m
                    fire_alpha = fire_alpha_0
                    fire_n_steps = 0
                    fire_n_resets += 1
            else:
                # Tallinen Eq. 6: v(t+Δt) = (1 − 10Δt)·v(t) + (Δt/m)·f(t)
                v *= damping_coeff
                v += force_coeff * f_total
                v[fixed_dofs] = 0.0

            u += dt * v
            if profile: _tick("velocity_update", t0)
            # _u_mat is a view of u — stays valid after in-place update

        tag = f" FIRE n_resets={fire_n_resets}" if fire else ""
        # Report and return the best-residual state seen, not the final iter.
        # Typical force per DOF ~ μ·a^(d-1); total RMS scale ~ √n_dof · μ·a^(d-1).
        abs_res        = best_res_sq ** 0.5
        best_rel_res   = (best_res_sq / res_norm_0) if res_norm_0 else float('inf')
        a_power        = 1 if is_cst else 2
        n_dof          = u.size
        elastic_scale  = (n_dof ** 0.5) * mu_scale * mesh_spacing ** a_power
        abs_res_norm   = abs_res / elastic_scale if elastic_scale > 0 else float('inf')
        accepted       = abs_res_norm < dr_abs_accept_tol
        status         = "accepted" if accepted else "rejected (>= abs_accept_tol)"
        print(f"    WARNING: DR max_iter={max_iter} reached "
              f"(rel_res={best_rel_res**0.5:.2e} abs_res_norm={abs_res_norm:.2e} "
              f"best_iter={best_iter}{tag}) [{status}]")
        return best_u, accepted
    finally:
        _signal.signal(_signal.SIGINT, _old_sigint)


def _scale_domain_x(
    nodes: np.ndarray,
    dN_all: np.ndarray,
    areas: np.ndarray,
    u: np.ndarray,
    s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return copies of (nodes, dN_all, areas, u) with the domain x-extent scaled by s.

    Affine x-scaling changes:
      nodes[:,0]   *= s   (reference x-coordinates)
      dN_all[:,:,0] /= s  (x-component of shape function gradients)
      areas         *= s  (triangle area scales linearly with x extent)
      u[0::2]       *= s  (x-displacements scale with domain)
    """
    nodes_s = nodes.copy()
    nodes_s[:, 0] *= s
    dN_s = dN_all.copy()
    dN_s[:, :, 0] /= s
    areas_s = areas * s
    u_s = u.copy()
    u_s[0::2] *= s
    return nodes_s, dN_s, areas_s, u_s


def optimize_domain_width_cst(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    dN_all: np.ndarray,
    areas: np.ndarray,
    F_g_inv_all: np.ndarray,
    s_min: float = 0.5,
    s_max: float = 4.0,
    n: int = 25,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the domain width scale s* ∈ [s_min, s_max] that minimises total strain energy.

    Implements Tallinen's per-step aspect-ratio sweep: the domain x-extent is affinely
    scaled to each candidate width, the energy is evaluated at the current (converged)
    displacement rescaled to that width, and the minimum-energy width is returned.

    No re-solving is needed — energy evaluation is O(n * n_elems).

    Parameters
    ----------
    nodes, elements, u, mu_field, lam_field, dN_all, areas, F_g_inv_all : current state
    s_min, s_max : range of scale factors (relative to current width)
    n            : number of candidate widths

    Returns
    -------
    s_best     : float          optimal scale factor
    nodes_opt  : (n_nodes, 2)   scaled reference coordinates
    dN_opt     : (n_elems,3,2)  scaled shape function gradients
    areas_opt  : (n_elems,)     scaled areas
    u_opt      : (2*n_nodes,)   scaled displacements
    """
    s_vals = np.linspace(s_min, s_max, n)
    energies = np.empty(n)
    for i, s in enumerate(s_vals):
        nodes_s, dN_s, areas_s, u_s = _scale_domain_x(nodes, dN_all, areas, u, s)
        energies[i] = compute_strain_energy_cst(
            nodes_s, elements, u_s, mu_field, lam_field, dN_s, areas_s, F_g_inv_all)
    i_best = int(np.argmin(energies))
    s_best = float(s_vals[i_best])
    nodes_opt, dN_opt, areas_opt, u_opt = _scale_domain_x(nodes, dN_all, areas, u, s_best)
    return s_best, nodes_opt, dN_opt, areas_opt, u_opt


class Simulation:
    """
    Stateful cortical-folding simulation.

    The simulation state (u, g_current, snapshots, g_history, step, plus the
    mutable nodes after width-optimisation) lives in instance attributes.
    Calling .run() continues from wherever the instance currently is.

    Typical usage:
        sim = Simulation(nodes, elements, cortex_mask,
                         mu_field, lam_field, fixed_dofs, ...)
        sim.run(g_max=1.8, solver='explicit', fire=True, ...)
        # Ctrl-C interrupts → state preserved in sim
        sim.run(g_max=1.8, solver='explicit', fire=True, ...)   # continues
        # Re-running after natural completion is a no-op
        sim.save('exp.npz')                # explicit cross-session save
        sim2 = Simulation.load('exp.npz', elements, cortex_mask,
                               mu_field, lam_field, fixed_dofs, ...)

    Kernel reset wipes the instance; rebuilding from cells naturally gives
    a fresh simulation with current parameters.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        cortex_mask: np.ndarray,
        mu_field: np.ndarray,
        lam_field: np.ndarray,
        fixed_dofs: np.ndarray,
        mesh_spacing: float = 1.0,
        K_bulk: float = 1.0,
        elem_normals: np.ndarray | None = None,
        g_field_shape: np.ndarray | None = None,
        pial_node_idx: np.ndarray | None = None,
        contact_x_boundary: float = 0.0,
        contact_right_wall: bool = False,
        pial_faces: np.ndarray | None = None,
        contact_mode: str = 'sharp',
        contact_r_excl: float | None = None,
        contact_algorithm: str = 'hash',
        contact_sided='off',
        material_model='tallinen',
        volumetric_smoothing: str = 'none',
        g_perturb: float = 0.0,
        g_perturb_seed: int = 0,
        plane_strain_growth: bool = True,
        g_density_shape: np.ndarray | None = None,
    ):
        self.elements = elements
        self.cortex_mask = cortex_mask
        self.mu_field = mu_field
        self.lam_field = lam_field
        self.fixed_dofs = fixed_dofs
        self.mesh_spacing = mesh_spacing
        self.K_bulk = K_bulk
        self.pial_node_idx = pial_node_idx
        self.contact_x_boundary = contact_x_boundary
        self.contact_right_wall = contact_right_wall
        self.pial_faces = pial_faces
        # Accept legacy contact-mode spellings from old checkpoints
        # ('paper' / 'smoothed' were the names before the sharp/smooth rename).
        self.contact_mode = _LEGACY_CONTACT_MODES.get(contact_mode, contact_mode)
        self.contact_r_excl = contact_r_excl
        if contact_algorithm not in ('hash', 'brute'):
            raise ValueError(
                f"contact_algorithm must be 'hash' or 'brute', got {contact_algorithm!r}")
        self.contact_algorithm = contact_algorithm
        # Self-contact penalty mode (5 options):
        #   'off' (default): Tallinen 2014 symmetric — penetration =
        #     h − |d_signed|, force along sign(d_signed)·n̂. Paper-faithful.
        #   'strict': sided unbounded — penetration = h − ref_side·d_signed
        #     (grows on wrong side); direction ref_side·n̂. Strong but
        #     diverges at high g when ref_side becomes stale.
        #   'soft_ramp': sided direction, symmetric ramp magnitude.
        #     penetration = h − |d_signed| (zero past |d|=h); direction
        #     ref_side·n̂. Bounded, but no wrong-side action beyond h.
        #   'soft_plateau': sided direction; ramp on correct side,
        #     constant max on wrong side. Bounded AND restores wrong-side
        #     nodes at any depth.
        #   'soft_gate': sided direction; ramp on correct side, ZERO
        #     on wrong side. Discontinuous at d_eff=0 (opt-in).
        # Bool aliases: False → 'off', True → 'strict'.
        _SIDED_OPTS = ('off', 'strict', 'soft_ramp', 'soft_plateau', 'soft_gate')
        if isinstance(contact_sided, bool):
            contact_sided = 'strict' if contact_sided else 'off'
        if contact_sided not in _SIDED_OPTS:
            raise ValueError(
                f"contact_sided must be one of {_SIDED_OPTS} (or bool); "
                f"got {contact_sided!r}")
        self.contact_sided = contact_sided
        if self.contact_sided != 'off':
            print(f"  contact_sided = {self.contact_sided!r} "
                  "(deviation from Tallinen 2014 symmetric)")
        # Material model. Stored as int code; resolved from str/int.
        # 'tallinen' is paper-faithful (Tallinen 2014). 'tallinen_invertible'
        # is the Stomakhin |J|-extension (Tallinen 2016 NPhys SI ref [4])
        # — opt-in only, GPU-only.
        from .material import material_model_int, _MODEL_NAME_TO_INT
        self.material_model = material_model_int(material_model)
        if self.material_model != 0:
            _int_to_name = {v: k for k, v in _MODEL_NAME_TO_INT.items()}
            print(f"  material_model = {_int_to_name[self.material_model]!r} "
                  "(deviation from Tallinen 2014 default)")
        # Volumetric smoothing — 'none' or 'bonet_burton'. Stored as the
        # string so save/load round-trips a human-readable value.
        # 'bonet_burton' = Bonet–Burton 1998 averaged nodal pressure
        # (Tallinen 2016 NPhys SI ref [5]). GPU-tet only.
        _vol_allowed = ('none', 'bonet_burton')
        vs = str(volumetric_smoothing).lower()
        if vs not in _vol_allowed:
            raise ValueError(
                f"volumetric_smoothing must be one of {_vol_allowed}; "
                f"got {volumetric_smoothing!r}")
        self.volumetric_smoothing = vs
        if vs != 'none':
            print(f"  volumetric_smoothing = {vs!r} (Tallinen 2016 NPhys "
                  "SI ref [5])")
        self.plane_strain_growth = plane_strain_growth

        self.is_cst = (elements.shape[1] == 3)
        self.dof_per_node = 2 if self.is_cst else 3
        self.n_dof = nodes.shape[0] * self.dof_per_node

        # Local mutable copy of nodes (may be scaled by width optimisation)
        self.nodes = nodes.copy()

        # Precompute once — reference mesh geometry never changes
        print("Precomputing mesh data...")
        if self.is_cst:
            self.dN_all, self.vols, self.normals = precompute_mesh_data_cst(
                self.nodes, self.elements, normals=elem_normals)
        else:
            self.dN_all, self.vols, self.normals = precompute_mesh_data(
                self.nodes, self.elements, normals=elem_normals)
        print(f"  Done. {len(self.elements)} elements, {self.nodes.shape[0]} nodes.")

        # 3D self-contact: precompute the reference-frame allowed-pair mask
        # once so the per-iter contact call only does the spatial query.
        self.contact_allowed = None
        self.contact_ref_side = None
        # GPU-side mirrors (created lazily when device='gpu' is first used)
        self.contact_pial_idx_gpu = None
        self.contact_pial_faces_gpu = None
        self.contact_allowed_gpu  = None
        self.contact_nodes_gpu    = None
        if (not self.is_cst
                and self.pial_node_idx is not None
                and self.pial_faces is not None):
            r_excl = (5.0 * self.mesh_spacing
                      if self.contact_r_excl is None else self.contact_r_excl)
            self.contact_r_excl = r_excl
            print(f"  Precomputing contact allowed-pairs mask "
                  f"(r_excl={r_excl:.4f}, n_pial={len(self.pial_node_idx)}, "
                  f"n_face={len(self.pial_faces)})...")
            self.contact_allowed = precompute_ref_allowed_pairs(
                self.nodes, self.pial_node_idx, self.pial_faces, r_excl)
            n_allowed = int(self.contact_allowed.sum())
            n_total   = self.contact_allowed.size
            print(f"  Allowed (node, face) pairs: {n_allowed}/{n_total} "
                  f"({100*n_allowed/n_total:.1f}%)")
            if self.contact_sided != 'off':
                # 'strict' / 'soft': reference-frame side per (node, face)
                # pair. Lets the penalty drive nodes toward the reference
                # half-space. See CLAUDE.md "Known Deviations".
                print(f"  Precomputing ref_side mask for contact_sided="
                      f"{self.contact_sided!r}...")
                self.contact_ref_side = precompute_ref_side(
                    self.nodes, self.pial_node_idx, self.pial_faces)
                n_pos = int((self.contact_ref_side > 0).sum())
                print(f"  ref_side: +1 → {n_pos}/{self.contact_ref_side.size} "
                      f"({100*n_pos/self.contact_ref_side.size:.1f}%), "
                      f"−1 → {self.contact_ref_side.size - n_pos}")
            else:
                # Symmetric Tallinen penalty path — no ref_side needed.
                self.contact_ref_side = None

        # Volumetric growth law (see growth.growth_factor_field).
        # g_field_shape alone: g = 1 + (G − 1)·g_field_shape (Tallinen Eq. 2).
        # With g_density_shape: g_field_shape carries the depth sigmoid σ
        # only and g_density_shape the relative fibre density ρ, entering
        # so that the stress-free volume added is ∝ ρ.
        if g_density_shape is not None:
            if g_field_shape is None:
                raise ValueError("g_density_shape requires g_field_shape.")
            g_density_shape = np.asarray(g_density_shape, dtype=np.float64)
            if g_density_shape.shape != np.shape(g_field_shape):
                raise ValueError(
                    f"g_density_shape shape {g_density_shape.shape} != "
                    f"g_field_shape shape {np.shape(g_field_shape)}.")
            if not np.all(np.isfinite(g_density_shape)) or g_density_shape.min() < 0.0:
                raise ValueError("g_density_shape must be finite and non-negative.")
        self.g_density_shape = g_density_shape
        if g_density_shape is not None:
            print("  volumetric growth law with g_density_shape")

        # g-field shape with optional random perturbation (Tallinen: noise in g field)
        self.g_shape = g_field_shape
        if g_perturb > 0.0 and self.g_shape is not None:
            rng = np.random.default_rng(g_perturb_seed)
            noise = rng.uniform(-g_perturb, g_perturb, size=len(self.g_shape))
            self.g_shape = self.g_shape * (1.0 + noise)
            self.g_shape = np.clip(self.g_shape, 0.0, None)
            print(f"  g_field_shape perturbed ±{g_perturb:.4f} (seed={g_perturb_seed})")

        # State — starts fresh
        self.u = np.zeros(self.n_dof)
        self.g_current = 1.0
        self.snapshots: list[np.ndarray] = []
        self.g_history: list[float] = []
        self.step = 0
        # Adaptive dg controller state (persists across .run() calls)
        self.dg_scale = 1.0
        self.recovery_count = 0

    def reset(self) -> None:
        """Wipe simulation state to fresh (keeps mesh/material/perturbed g_shape)."""
        self.u = np.zeros(self.n_dof)
        self.g_current = 1.0
        self.snapshots = []
        self.g_history = []
        self.step = 0
        self.dg_scale = 1.0
        self.recovery_count = 0

    def save(self, path: str) -> None:
        """Save everything needed to reconstruct this Simulation: state,
        mesh, material, BCs, contact, scalars, and precomputed normals.

        Load with: `Simulation.load(path)` — no other arguments needed.
        """
        np.savez(
            path,
            # State
            u=self.u,
            g_current=self.g_current,
            step=self.step,
            snapshots=np.array(self.snapshots) if self.snapshots else np.zeros((0, self.n_dof)),
            g_history=np.array(self.g_history),
            # Adaptive dg controller state
            dg_scale=self.dg_scale,
            recovery_count=self.recovery_count,
            # Mesh & topology
            nodes=self.nodes,
            elements=self.elements,
            cortex_mask=self.cortex_mask,
            fixed_dofs=self.fixed_dofs,
            # Material
            mu_field=self.mu_field,
            lam_field=self.lam_field,
            # Scalars
            mesh_spacing=self.mesh_spacing,
            K_bulk=self.K_bulk,
            contact_x_boundary=self.contact_x_boundary,
            contact_right_wall=self.contact_right_wall,
            plane_strain_growth=self.plane_strain_growth,
            # Optional arrays — empty sentinel for None
            g_shape=self.g_shape if self.g_shape is not None else np.array([]),
            g_density_shape=(self.g_density_shape if self.g_density_shape is not None
                             else np.array([])),
            pial_node_idx=self.pial_node_idx if self.pial_node_idx is not None else np.array([], dtype=np.int64),
            pial_faces=self.pial_faces if self.pial_faces is not None else np.zeros((0, 3), dtype=np.int64),
            contact_mode=self.contact_mode,
            contact_r_excl=self.contact_r_excl if self.contact_r_excl is not None else -1.0,
            contact_algorithm=self.contact_algorithm,
            contact_sided=str(self.contact_sided),
            material_model=int(self.material_model),
            volumetric_smoothing=self.volumetric_smoothing,
            # Precomputed normals (so the loaded sim re-derives dN/vols
            # consistently regardless of how original elem_normals was set)
            normals=self.normals,
        )
        print(f"  Saved Simulation state to {path}")

    @classmethod
    def load(cls, path: str) -> "Simulation":
        """Reconstruct a Simulation entirely from a saved file. No other
        arguments are needed — mesh, material, BCs, and contact data are
        all stored in the .npz."""
        data = np.load(path, allow_pickle=False)
        g_shape_saved = data['g_shape']
        # Checkpoints without g_density_shape: g_shape is the full profile
        # and g = 1 + (G − 1)·g_shape.
        g_density_saved = (data['g_density_shape'] if 'g_density_shape' in data.files
                           else np.array([]))
        pial_idx_saved = data['pial_node_idx']
        pial_faces_saved = data['pial_faces'] if 'pial_faces' in data.files else np.zeros((0, 3), dtype=np.int64)
        r_excl_saved = float(data['contact_r_excl']) if 'contact_r_excl' in data.files else -1.0

        sim = cls(
            nodes=data['nodes'],
            elements=data['elements'],
            cortex_mask=data['cortex_mask'],
            mu_field=data['mu_field'],
            lam_field=data['lam_field'],
            fixed_dofs=data['fixed_dofs'],
            mesh_spacing=float(data['mesh_spacing']),
            K_bulk=float(data['K_bulk']),
            elem_normals=data['normals'],
            g_field_shape=g_shape_saved if g_shape_saved.size > 0 else None,
            pial_node_idx=pial_idx_saved if pial_idx_saved.size > 0 else None,
            pial_faces=pial_faces_saved if pial_faces_saved.size > 0 else None,
            contact_mode=str(data['contact_mode']) if 'contact_mode' in data.files else 'sharp',
            contact_r_excl=r_excl_saved if r_excl_saved > 0 else None,
            contact_algorithm=str(data['contact_algorithm']) if 'contact_algorithm' in data.files else 'hash',
            # Legacy checkpoints predate the optional-pushback flag; default
            # to True so reload matches the behavior they were saved under.
            # Legacy: old saves stored an int (0 / 1) → map to str.
            # Pre-flag saves default to 'strict' so reload matches the
            # always-sided behaviour they were saved under.
            contact_sided=(
                _decode_contact_sided(data['contact_sided'])
                if 'contact_sided' in data.files else 'strict'),
            # Legacy checkpoints predate the material-model option; default
            # to 0 (tallinen, paper-faithful).
            material_model=int(data['material_model']) if 'material_model' in data.files else 0,
            # Legacy checkpoints predate volumetric smoothing; default 'none'.
            volumetric_smoothing=(str(data['volumetric_smoothing'])
                                  if 'volumetric_smoothing' in data.files else 'none'),
            contact_x_boundary=float(data['contact_x_boundary']),
            contact_right_wall=bool(data['contact_right_wall']),
            plane_strain_growth=bool(data['plane_strain_growth']) if 'plane_strain_growth' in data.files else True,
            g_perturb=0.0,   # perturbation already baked into g_shape_saved
            g_density_shape=g_density_saved if g_density_saved.size > 0 else None,
        )
        sim.u = data['u'].copy()
        sim.g_current = float(data['g_current'])
        sim.step = int(data['step'])
        sim.snapshots = [s for s in data['snapshots']]
        sim.g_history = [float(g) for g in data['g_history']]
        # Adaptive dg controller state — older saves without these default to fresh state
        sim.dg_scale = float(data['dg_scale']) if 'dg_scale' in data.files else 1.0
        sim.recovery_count = int(data['recovery_count']) if 'recovery_count' in data.files else 0
        print(f"  Loaded Simulation state from {path}: g={sim.g_current:.4f}, "
              f"{len(sim.snapshots)} snapshots, step={sim.step}")
        return sim

    def run(
        self,
        g_max: float = 1.5,
        dg: float = 0.005,
        dg_min: float | None = None,
        dg_recovery_K: int = 3,
        tol: float = 1e-6,
        max_iter: int = 30,
        profile: bool = False,
        solver: str = 'newton',
        dr_max_iter: int = 5000,
        dr_tol: float = 1e-4,
        device: str = 'cpu',
        fire: bool = False,
        fire_dt_factor: float = 10.0,
        fire_N_min: int = 5,
        fire_f_inc: float = 1.1,
        fire_f_dec: float = 0.5,
        fire_alpha_0: float = 0.1,
        fire_f_alpha: float = 0.99,
        dt_factor: float = 0.05,
        dr_abs_accept_tol: float = 1e-3,
        point_force_dof: int | None = None,
        point_force_magnitude: float = 0.0,
        point_force_steps: int = 5,
        optimize_width: bool = False,
        width_s_min: float = 0.5,
        width_s_max: float = 4.0,
        width_n_candidates: int = 25,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """
        Continue the simulation from self.g_current up to g_max.

        If self.g_current >= g_max already, returns cached snapshots
        immediately (no computation). On KeyboardInterrupt, state is
        preserved in self — re-call .run() to continue.

        Returns
        -------
        snapshots : list of u arrays (cumulative across .run() calls)
        g_history : (n_total,) growth factors at each snapshot
        nodes_out : current reference coordinates
        """
        if self.g_current >= g_max - 1e-10:
            print(f"  Already at g={self.g_current:.4f} — nothing to do "
                  f"({len(self.snapshots)} snapshots cached)")
            return self.snapshots, np.array(self.g_history), self.nodes

        # Adaptive dg controller: base increment + global floor + climb-back hysteresis.
        # dg_min defaults to dg/64 — six halvings of headroom from the base.
        if dg_min is None:
            dg_min = dg / 64.0

        # Point force for sulcus initiation (explicit solver only)
        if solver == 'explicit' and point_force_dof is not None and point_force_magnitude != 0.0:
            _pf = np.zeros(self.n_dof)
            _pf[point_force_dof] = point_force_magnitude
        else:
            _pf = None

        def _fmt_scale(s: float) -> str:
            if s >= 1.0:
                return ""
            return f"  [scale=1/{int(round(1.0 / s))}]"

        try:
            while self.g_current < g_max - 1e-10:
                self.step += 1

                # Point force: active for first `point_force_steps` total load steps
                point_force = _pf if (solver == 'explicit' and self.step <= point_force_steps) else None
                if point_force is not None and self.step == 1:
                    print(f"  Applying point force (DOF={point_force_dof}, "
                          f"mag={point_force_magnitude:.4g}) for {point_force_steps} steps")
                if _pf is not None and self.step == point_force_steps + 1:
                    print(f"  Point force removed at step {self.step}")

                # Start each step at the persistent dg_scale; in-step halvings shrink dg_current.
                dg_current = dg * self.dg_scale
                halvings_done = 0

                while True:
                    if dg_current < dg_min:
                        print(f"  ERROR: step failed — dg_current={dg_current:.4e} fell below "
                              f"dg_min={dg_min:.4e}. Stopping.")
                        return self.snapshots, np.array(self.g_history), self.nodes

                    g_target = min(self.g_current + dg_current, g_max)

                    # Build per-element g_field
                    if self.g_shape is not None:
                        g_field = growth_factor_field(
                            g_target, self.g_shape, self.g_density_shape,
                            plane_strain=self.plane_strain_growth)
                    else:
                        g_field = np.ones(len(self.elements))
                        g_field[self.cortex_mask] = g_target

                    F_g_inv_all = precompute_growth_inv(
                        g_field, self.normals, plane_strain=self.plane_strain_growth)

                    effective_scale = dg_current / dg
                    print(f"Step {self.step}  g={g_target:.4f}{_fmt_scale(effective_scale)}")

                    if solver == 'newton':
                        u_new, success = newton_raphson(
                            self.nodes, self.elements, self.u,
                            g_field, self.mu_field, self.lam_field, self.fixed_dofs,
                            self.dN_all, self.vols, self.normals, F_g_inv_all,
                            tol=tol, max_iter=max_iter, profile=profile,
                        )
                    elif solver == 'explicit':
                        u_new, success = explicit_dr(
                            self.nodes, self.elements, self.u,
                            self.mu_field, self.lam_field, self.fixed_dofs,
                            self.dN_all, self.vols, F_g_inv_all,
                            mesh_spacing=self.mesh_spacing,
                            K_bulk=self.K_bulk,
                            tol=dr_tol, max_iter=dr_max_iter,
                            profile=profile,
                            point_force=point_force,
                            pial_node_idx=self.pial_node_idx,
                            device=device,
                            contact_x_boundary=self.contact_x_boundary,
                            contact_right_wall=self.contact_right_wall,
                            pial_faces=self.pial_faces,
                            contact_allowed=self.contact_allowed,
                            contact_ref_side=self.contact_ref_side,
                            contact_mode=self.contact_mode,
                            contact_algorithm=self.contact_algorithm,
                            contact_sided=self.contact_sided,
                            material_model=self.material_model,
                            volumetric_smoothing=self.volumetric_smoothing,
                            fire=fire,
                            fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min,
                            fire_f_inc=fire_f_inc, fire_f_dec=fire_f_dec,
                            fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
                            dt_factor=dt_factor,
                            dr_abs_accept_tol=dr_abs_accept_tol,
                            mu_scale=float(self.mu_field.mean()),
                        )
                    else:
                        raise ValueError(f"Unknown solver: {solver!r}. Choose 'newton' or 'explicit'.")

                    if success:
                        # Adaptive dg controller update
                        if halvings_done == 0:
                            # Easy step at current scale — climb back after K consecutive
                            self.recovery_count += 1
                            if self.recovery_count >= dg_recovery_K and self.dg_scale < 1.0:
                                self.dg_scale = min(1.0, 2.0 * self.dg_scale)
                                self.recovery_count = 0
                                print(f"  dg_scale promoted to {self.dg_scale}")
                        else:
                            # Needed halvings — ratchet scale to whatever worked
                            self.dg_scale = dg_current / dg
                            self.recovery_count = 0

                        self.u = u_new
                        self.g_current = g_target

                        # Tallinen per-step width optimisation (CST only)
                        if optimize_width and self.is_cst:
                            s_opt, self.nodes, self.dN_all, self.vols, self.u = optimize_domain_width_cst(
                                self.nodes, self.elements, self.u, self.mu_field, self.lam_field,
                                self.dN_all, self.vols, F_g_inv_all,
                                s_min=width_s_min, s_max=width_s_max, n=width_n_candidates,
                            )
                            print(f"  Width optimised: s={s_opt:.4f}")

                        self.snapshots.append(self.u.copy())
                        self.g_history.append(self.g_current)
                        break
                    else:
                        dg_current *= 0.5
                        halvings_done += 1
        except KeyboardInterrupt:
            # The interrupted step did not complete — roll back the counter
            # so a subsequent .run() call re-attempts it instead of skipping.
            interrupted_step = self.step
            if len(self.snapshots) < self.step:
                self.step -= 1
            print(f"\n  Interrupted at step {interrupted_step} (g={self.g_current:.4f}) — "
                  f"{len(self.snapshots)} snapshots in sim.")

        return self.snapshots, np.array(self.g_history), self.nodes


def run(
    nodes: np.ndarray,
    elements: np.ndarray,
    cortex_mask: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    fixed_dofs: np.ndarray,
    g_max: float = 1.5,
    dg: float = 0.005,
    dg_min: float | None = None,
    dg_recovery_K: int = 3,
    tol: float = 1e-6,
    max_iter: int = 30,
    profile: bool = False,
    elem_normals: np.ndarray | None = None,
    g_field_shape: np.ndarray | None = None,
    solver: str = 'newton',
    mesh_spacing: float = 1.0,
    K_bulk: float = 1.0,
    dr_max_iter: int = 5000,
    dr_tol: float = 1e-4,
    pial_node_idx: np.ndarray | None = None,
    contact_x_boundary: float = 0.0,
    contact_right_wall: bool = False,
    pial_faces: np.ndarray | None = None,
    contact_mode: str = 'sharp',
    contact_r_excl: float | None = None,
    contact_algorithm: str = 'hash',
    point_force_dof: int | None = None,
    point_force_magnitude: float = 0.0,
    point_force_steps: int = 5,
    g_perturb: float = 0.0,
    g_perturb_seed: int = 0,
    plane_strain_growth: bool = True,
    device: str = 'cpu',
    fire: bool = False,
    fire_dt_factor: float = 10.0,
    fire_N_min: int = 5,
    fire_f_inc: float = 1.1,
    fire_f_dec: float = 0.5,
    fire_alpha_0: float = 0.1,
    fire_f_alpha: float = 0.99,
    dt_factor: float = 0.05,
    dr_abs_accept_tol: float = 1e-3,
    optimize_width: bool = False,
    width_s_min: float = 0.5,
    width_s_max: float = 4.0,
    width_n_candidates: int = 25,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Function wrapper around `Simulation` — convenience for one-shot runs.

    Each call constructs a fresh `Simulation` and runs it once — there is
    no resume behaviour at this level. For interruptable / resumable
    simulations, use the `Simulation` class directly:

        sim = Simulation(nodes, elements, cortex_mask,
                         mu_field, lam_field, fixed_dofs, ...)
        sim.run(g_max=..., ...)
    """
    sim = Simulation(
        nodes, elements, cortex_mask, mu_field, lam_field, fixed_dofs,
        mesh_spacing=mesh_spacing, K_bulk=K_bulk,
        elem_normals=elem_normals, g_field_shape=g_field_shape,
        pial_node_idx=pial_node_idx,
        contact_x_boundary=contact_x_boundary,
        contact_right_wall=contact_right_wall,
        pial_faces=pial_faces,
        contact_mode=contact_mode,
        contact_r_excl=contact_r_excl,
        contact_algorithm=contact_algorithm,
        g_perturb=g_perturb, g_perturb_seed=g_perturb_seed,
        plane_strain_growth=plane_strain_growth,
    )
    return sim.run(
        g_max=g_max, dg=dg, dg_min=dg_min, dg_recovery_K=dg_recovery_K,
        tol=tol, max_iter=max_iter, profile=profile,
        solver=solver, dr_max_iter=dr_max_iter, dr_tol=dr_tol,
        device=device,
        fire=fire, fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min,
        fire_f_inc=fire_f_inc, fire_f_dec=fire_f_dec,
        fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
        dt_factor=dt_factor,
        dr_abs_accept_tol=dr_abs_accept_tol,
        point_force_dof=point_force_dof,
        point_force_magnitude=point_force_magnitude,
        point_force_steps=point_force_steps,
        optimize_width=optimize_width,
        width_s_min=width_s_min, width_s_max=width_s_max,
        width_n_candidates=width_n_candidates,
    )
