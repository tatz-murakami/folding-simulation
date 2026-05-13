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
If Newton-Raphson fails (element inversion or non-convergence), the load
increment is halved and retried up to max_step_halvings times.
"""

import time
import numpy as np
from pypardiso import spsolve
from .fem import (assemble, assemble_residual, assemble_residual_cst,
                  min_jacobian, precompute_mesh_data, precompute_mesh_data_cst,
                  precompute_growth_inv, make_cst_buffers,
                  compute_strain_energy_cst)
from .contact import contact_penalty_force, apply_lateral_contact_projection


J_MIN_SAFE   = 0.1   # minimum det(F_e) allowed during line search
MAX_LS_ITER  = 12    # max backtracking halvings per Newton step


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
    dN_all, areas, F_g_inv_all,
    mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
    contact_x_boundary=0.0, contact_right_wall=False,
    fire=False,
    fire_dt_factor=10.0, fire_N_min=5, fire_f_inc=1.1,
    fire_f_dec=0.5, fire_alpha_0=0.1, fire_f_alpha=0.99,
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
    dt            = 0.05 * a / np.sqrt(K_bulk)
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

    for iteration in range(max_iter):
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
            return cp.asnumpy(u_gpu), False

        if res_norm_0 is None:
            res_norm_0 = res_sq if res_sq > 1e-28 else 1.0

        rel_res = res_sq / res_norm_0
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
    print(f"    WARNING: DR (GPU) max_iter={max_iter} reached "
          f"(rel_res={rel_res**0.5:.2e}{tag})")
    return cp.asnumpy(u_gpu), True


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
    fire: bool = False,
    fire_dt_factor: float = 10.0,
    fire_N_min: int = 5,
    fire_f_inc: float = 1.1,
    fire_f_dec: float = 0.5,
    fire_alpha_0: float = 0.1,
    fire_f_alpha: float = 0.99,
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

    # Dispatch to GPU path early — avoids duplicating the parameter setup below
    if device == 'gpu':
        if not is_cst:
            raise ValueError("GPU path only supported for CST elements (2D).")
        return _explicit_dr_gpu(
            nodes, elements, u, mu_field, lam_field, fixed_dofs,
            dN_all, vols_or_areas, F_g_inv_all,
            mesh_spacing, K_bulk, tol, max_iter, profile, point_force, pial_node_idx,
            contact_x_boundary=contact_x_boundary, contact_right_wall=contact_right_wall,
            fire=fire,
            fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min, fire_f_inc=fire_f_inc,
            fire_f_dec=fire_f_dec, fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
        )
    dof_per_node = 2 if is_cst else 3

    # Physics-derived DR parameters (Tallinen Eqs. 6–7)
    a   = mesh_spacing
    dt  = 0.05 * a / np.sqrt(K_bulk)
    m   = a**2 if is_cst else a**3
    damping_coeff = 1.0 - 10.0 * dt
    force_coeff   = dt / m

    u = u.copy()
    v = np.zeros_like(u)
    f_total = np.empty_like(u)
    res_norm_0 = None
    rel_res = 1.0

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

    for iteration in range(max_iter):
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
        except ValueError:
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
            return u, False

        if res_norm_0 is None:
            res_norm_0 = res_sq if res_sq > 1e-28 else 1.0

        rel_res = res_sq / res_norm_0   # compare squared norms — same convergence criterion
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

        # Contact penalty (Tallinen: E_c = 4Ka²(h−d)²/h, h=a/3)
        if pial_node_idx is not None:
            if profile: t0_c = time.perf_counter()
            f_total += contact_penalty_force(
                pial_node_idx, nodes, u, mesh_spacing, K_bulk,
                x_boundary=contact_x_boundary, right_wall=contact_right_wall)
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
    print(f"    WARNING: DR max_iter={max_iter} reached (rel_res={rel_res**0.5:.2e}{tag})")
    return u, True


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


def run(
    nodes: np.ndarray,
    elements: np.ndarray,
    cortex_mask: np.ndarray,
    mu_field: np.ndarray,
    lam_field: np.ndarray,
    fixed_dofs: np.ndarray,
    g_max: float = 1.5,
    n_steps: int = 50,
    tol: float = 1e-6,
    max_iter: int = 30,
    max_step_halvings: int = 4,
    profile: bool = False,
    elem_normals: np.ndarray | None = None,
    g_field_shape: np.ndarray | None = None,
    # ---- explicit solver options ----
    solver: str = 'newton',
    mesh_spacing: float = 1.0,
    K_bulk: float = 1.0,
    dr_max_iter: int = 5000,
    dr_tol: float = 1e-4,
    # ---- self-contact (explicit solver only, Tallinen lateral projection) ----
    pial_node_idx: np.ndarray | None = None,
    contact_x_boundary: float = 0.0,
    contact_right_wall: bool = False,
    # ---- sulcus initiation (explicit solver only) ----
    point_force_dof: int | None = None,
    point_force_magnitude: float = 0.0,
    point_force_steps: int = 5,
    # ---- g-field perturbation ----
    g_perturb: float = 0.0,
    g_perturb_seed: int = 0,
    # ---- device selection ----
    device: str = 'cpu',
    # ---- FIRE optimizer ----
    fire: bool = False,
    fire_dt_factor: float = 10.0,
    fire_N_min: int = 5,
    fire_f_inc: float = 1.1,
    fire_f_dec: float = 0.5,
    fire_alpha_0: float = 0.1,
    fire_f_alpha: float = 0.99,
    # ---- domain width optimisation (Tallinen per-step aspect-ratio sweep) ----
    optimize_width: bool = False,
    width_s_min: float = 0.5,
    width_s_max: float = 4.0,
    width_n_candidates: int = 25,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Incremental growth loading with adaptive step-size reduction.

    Supports two solvers:
    - 'newton'   : implicit Newton-Raphson (default; fast per step, may struggle
                   at bifurcation)
    - 'explicit' : explicit dynamic relaxation (Tallinen protocol; robust at
                   bifurcation, no K matrix, slower per g step)

    Parameters
    ----------
    elem_normals  : (n_elems, 3) optional — true pial surface normals per element.
                    If None, falls back to radial-from-origin (annulus only).
    g_field_shape : (n_elems,) optional — normalised growth profile in [0, 1].
                    At each step, g_field = 1 + (g_target - 1) * g_field_shape.
                    This implements the sigmoid profile from Tallinen Eq. 2.
                    If None, falls back to binary cortex_mask step profile.
    solver        : 'newton' or 'explicit'
    mesh_spacing  : characteristic element size a (e.g. T/nx); used to derive
                    Δt = 0.05a/√K and nodal mass m = a² (CST) or a³ (tet)
    K_bulk        : bulk modulus K; used to derive stable time step
    dr_max_iter   : max iterations per load step for explicit solver
    dr_tol        : convergence tolerance for explicit solver (relative)
    pial_node_idx : pial surface node indices (z=0 layer, sorted by x) for
                    Tallinen self-contact penalty (explicit solver only)
    K_bulk        : bulk modulus for contact stiffness
    contact_a     : mesh spacing for contact offset h = a/3
    point_force_dof       : DOF index for sulcus-initiation point force
    point_force_magnitude : force magnitude (negative = downward for y-DOF)
    point_force_steps     : number of load steps to apply the point force
    g_perturb     : if > 0, multiply g_field_shape by (1 + uniform noise in
                    [-g_perturb, g_perturb]) to break symmetry (Tallinen protocol)
    g_perturb_seed: RNG seed for reproducible perturbation
    optimize_width : if True, sweep domain x-width at each g step (CST only) and
                     adopt the width minimising total strain energy (Tallinen protocol)
    width_s_min    : minimum scale factor for width sweep (relative to current width)
    width_s_max    : maximum scale factor for width sweep (relative to current width)
    width_n_candidates : number of candidate widths in [s_min, s_max]

    Returns
    -------
    snapshots : list of u arrays (one per converged load step)
    g_history : (n_converged,) growth factors at each snapshot
    nodes_out : (n_nodes, 2) or (n_nodes, 3) reference coordinates after all
                width scalings (use with snapshots for deformed positions)
    """
    is_cst = (elements.shape[1] == 3)
    dof_per_node = 2 if is_cst else 3
    n_dof = nodes.shape[0] * dof_per_node
    u = np.zeros(n_dof)
    g_current = 1.0
    delta_g = (g_max - 1.0) / n_steps
    nodes = nodes.copy()   # local mutable copy; may be scaled by width optimisation

    # Precompute once — reference mesh geometry never changes
    print("Precomputing mesh data...")
    if is_cst:
        dN_all, vols, normals = precompute_mesh_data_cst(nodes, elements, normals=elem_normals)
    else:
        dN_all, vols, normals = precompute_mesh_data(nodes, elements, normals=elem_normals)
    print(f"  Done. {len(elements)} elements, {nodes.shape[0]} nodes.")

    # g-field shape with optional random perturbation (Tallinen: noise in g field)
    g_shape = g_field_shape
    if g_perturb > 0.0 and g_shape is not None:
        rng = np.random.default_rng(g_perturb_seed)
        noise = rng.uniform(-g_perturb, g_perturb, size=len(g_shape))
        g_shape = g_shape * (1.0 + noise)
        g_shape = np.clip(g_shape, 0.0, None)
        print(f"  g_field_shape perturbed ±{g_perturb:.4f} (seed={g_perturb_seed})")

    # Point force for sulcus initiation (explicit solver only)
    if solver == 'explicit' and point_force_dof is not None and point_force_magnitude != 0.0:
        _pf = np.zeros(n_dof)
        _pf[point_force_dof] = point_force_magnitude
    else:
        _pf = None

    snapshots = []
    g_history = []
    step = 0

    try:
        while g_current < g_max - 1e-10:
            step += 1
            dg = delta_g

            # Point force: active for first `point_force_steps` load steps
            point_force = _pf if (solver == 'explicit' and step <= point_force_steps) else None
            if point_force is not None and step == 1:
                print(f"  Applying point force (DOF={point_force_dof}, "
                      f"mag={point_force_magnitude:.4g}) for {point_force_steps} steps")
            if _pf is not None and step == point_force_steps + 1:
                print(f"  Point force removed at step {step}")

            for halving in range(max_step_halvings + 1):
                g_target = min(g_current + dg, g_max)

                # Build per-element g_field
                if g_shape is not None:
                    g_field = 1.0 + (g_target - 1.0) * g_shape
                else:
                    g_field = np.ones(len(elements))
                    g_field[cortex_mask] = g_target

                F_g_inv_all = precompute_growth_inv(g_field, normals)

                print(f"Step {step}  g={g_target:.4f}" +
                      (f"  [halved x{halving}]" if halving > 0 else ""))

                if solver == 'newton':
                    u_new, success = newton_raphson(
                        nodes, elements, u,
                        g_field, mu_field, lam_field, fixed_dofs,
                        dN_all, vols, normals, F_g_inv_all,
                        tol=tol, max_iter=max_iter, profile=profile,
                    )
                elif solver == 'explicit':
                    u_new, success = explicit_dr(
                        nodes, elements, u,
                        mu_field, lam_field, fixed_dofs,
                        dN_all, vols, F_g_inv_all,
                        mesh_spacing=mesh_spacing,
                        K_bulk=K_bulk,
                        tol=dr_tol, max_iter=dr_max_iter,
                        profile=profile,
                        point_force=point_force,
                        pial_node_idx=pial_node_idx,
                        device=device,
                        contact_x_boundary=contact_x_boundary,
                        contact_right_wall=contact_right_wall,
                        fire=fire,
                        fire_dt_factor=fire_dt_factor, fire_N_min=fire_N_min,
                        fire_f_inc=fire_f_inc, fire_f_dec=fire_f_dec,
                        fire_alpha_0=fire_alpha_0, fire_f_alpha=fire_f_alpha,
                    )
                else:
                    raise ValueError(f"Unknown solver: {solver!r}. Choose 'newton' or 'explicit'.")

                if success:
                    u = u_new
                    g_current = g_target

                    # Tallinen per-step width optimisation (CST only)
                    if optimize_width and is_cst:
                        s_opt, nodes, dN_all, vols, u = optimize_domain_width_cst(
                            nodes, elements, u, mu_field, lam_field,
                            dN_all, vols, F_g_inv_all,
                            s_min=width_s_min, s_max=width_s_max, n=width_n_candidates,
                        )
                        print(f"  Width optimised: s={s_opt:.4f}")

                    snapshots.append(u.copy())
                    g_history.append(g_current)
                    break
                else:
                    dg *= 0.5
                    if halving == max_step_halvings:
                        print(f"  ERROR: step failed after {max_step_halvings} halvings. Stopping.")
                        return snapshots, np.array(g_history), nodes
    except KeyboardInterrupt:
        print(f"\n  Interrupted at step {step} (g={g_current:.4f}) — "
              f"returning {len(snapshots)} snapshots.")

    return snapshots, np.array(g_history), nodes
