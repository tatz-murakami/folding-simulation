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
from .fem import assemble, min_jacobian, precompute_mesh_data, precompute_growth_inv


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
) -> list[np.ndarray]:
    """
    Incremental growth loading with adaptive step-size reduction.

    Precomputes mesh geometry data once, then reuses it for every assembly.
    F_g_inv is recomputed once per load step.
    """
    n_dof = nodes.shape[0] * 3
    u = np.zeros(n_dof)
    g_field = np.ones(len(elements))
    g_current = 1.0
    delta_g = (g_max - 1.0) / n_steps

    # Precompute once — reference mesh geometry never changes
    print("Precomputing mesh data...")
    dN_all, vols, normals = precompute_mesh_data(nodes, elements)
    print(f"  Done. {len(elements)} elements, {nodes.shape[0]} nodes.")

    snapshots = []
    g_history = []
    step = 0

    while g_current < g_max - 1e-10:
        step += 1
        dg = delta_g

        for halving in range(max_step_halvings + 1):
            g_target = min(g_current + dg, g_max)
            g_field[cortex_mask] = g_target

            F_g_inv_all = precompute_growth_inv(g_field, normals)

            print(f"Step {step}  g={g_target:.4f}" +
                  (f"  [halved x{halving}]" if halving > 0 else ""))

            u_new, success = newton_raphson(
                nodes, elements, u,
                g_field, mu_field, lam_field, fixed_dofs,
                dN_all, vols, normals, F_g_inv_all,
                tol=tol, max_iter=max_iter, profile=profile,
            )

            if success:
                u = u_new
                g_current = g_target
                snapshots.append(u.copy())
                g_history.append(g_current)
                break
            else:
                dg *= 0.5
                g_field[cortex_mask] = g_current
                if halving == max_step_halvings:
                    print(f"  ERROR: step failed after {max_step_halvings} halvings. Stopping.")
                    return snapshots, np.array(g_history)

    return snapshots, np.array(g_history)
