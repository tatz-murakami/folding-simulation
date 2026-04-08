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

import numpy as np
from scipy.sparse.linalg import spsolve
from .fem import assemble, min_jacobian, precompute_mesh_data, precompute_growth_inv


J_MIN_SAFE   = 0.1   # minimum det(F_e) allowed during line search
MAX_LS_ITER  = 12    # max backtracking halvings per Newton step


def apply_boundary_conditions(K, R: np.ndarray, fixed_dofs: np.ndarray):
    """Zero-displacement Dirichlet BCs on sparse K."""
    R = R.copy()
    R[fixed_dofs] = 0.0
    K = K.tolil()
    K[fixed_dofs, :] = 0.0
    K[:, fixed_dofs] = 0.0
    K[fixed_dofs, fixed_dofs] = 1.0
    return K.tocsr(), R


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
) -> tuple[np.ndarray, bool]:
    """
    Newton-Raphson solve for equilibrium at fixed g_field.

    Returns (u_converged, success).
    """
    u = u.copy()
    res_norm_0 = None

    for iteration in range(max_iter):
        try:
            R, K = assemble(
                nodes, elements, u, g_field, mu_field, lam_field,
                dN_all=dN_all, vols=vols, F_g_inv_all=F_g_inv_all, normals=normals,
            )
        except ValueError:
            return u, False

        K, R = apply_boundary_conditions(K, R, fixed_dofs)

        res_norm = np.linalg.norm(R)
        if not np.isfinite(res_norm):
            return u, False

        if res_norm_0 is None:
            res_norm_0 = res_norm if res_norm > 1e-14 else 1.0

        rel_res = res_norm / res_norm_0
        if rel_res < tol:
            print(f"    NR converged in {iteration} iterations (rel_res={rel_res:.2e})")
            return u, True

        du = spsolve(K, -R)
        if not np.all(np.isfinite(du)):
            return u, False

        # Line search: ensure all det(F_e) > J_MIN_SAFE before full assembly
        alpha = 1.0
        for _ in range(MAX_LS_ITER):
            J_min = min_jacobian(
                nodes, elements, u + alpha * du, g_field,
                dN_all=dN_all, F_g_inv_all=F_g_inv_all, normals=normals,
            )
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
                tol=tol, max_iter=max_iter,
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
