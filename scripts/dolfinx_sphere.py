"""
Tallinen 2014 cortical-folding sphere shell, solved with DOLFINx.

Phase C: bulk physics (Phase B) + Tallinen pial self-contact penalty
`4·K·a²·(h − d)²/h` (sharp mode). Contact contribution lives in the
*residual only* (Jacobian is unchanged) — a fixed-point-on-contact-set
Newton; the Jacobian is the consistent bulk tangent that UFL derives
automatically.

Run with the conda env:
    ~/app/miniconda3/envs/folding-dolfinx/bin/python scripts/dolfinx_sphere.py

Why hand-rolled Newton instead of dolfinx.fem.petsc.NonlinearProblem +
SNES?  SNES wraps its F/J callbacks tightly; injecting an extra
contact contribution per iteration without breaking BC lifting is
fiddly.  The bulk Newton on this problem converges in 3 iters per step
(Phase B), so a hand-rolled loop with a HYPRE-preconditioned CG
linear solve is straightforward and transparent.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from mpi4py import MPI
import petsc4py.PETSc as PETSc

import ufl
import dolfinx
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import (
    assemble_vector, assemble_matrix,
    create_vector, create_matrix,
    apply_lifting, set_bc,
)
from basix.ufl import element

# Repo on PYTHONPATH for mesh/, src/folding_simulation/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from mesh import sphere_3d
from folding_simulation.contact import (
    pial_contact_force_3d, precompute_ref_allowed_pairs,
)
from folding_simulation.postprocess_3d import pial_surface_triangles


# ---- Parameters -----------------------------------------------------------

R          = 1.0
T          = 0.1
MESH_SIZE  = 0.04        # production — Tallinen wavelength resolvable
MU         = 1.0
K_BULK     = 5.0 * MU    # ν ≈ 0.4 per Tallinen 3D
CONTACT_MODE = 'sharp'   # 'sharp' = Tallinen literal; 'smooth' = quadratic
R_EXCL_FACTOR = 5.0      # exclude pairs closer than 5·mesh_spacing in reference
G_MAX      = 2.30
DG         = 0.05
NEWTON_TOL = 1e-8
NEWTON_MAX = 30

OUT_DIR    = os.path.join(HERE, "..", "results_dolfinx")
os.makedirs(OUT_DIR, exist_ok=True)


# ---- Mesh -----------------------------------------------------------------

print(f"dolfinx {dolfinx.__version__}")
print(f"Generating mesh (R={R}, T={T}, mesh_size={MESH_SIZE})...")
nodes, tets, cortex_mask, _fixed_legacy, _en_legacy, *_ = sphere_3d.generate(
    R=R, T=T, mesh_size=MESH_SIZE, mesh_size_factor_inner=2.0, seed=0,
)
print(f"  nodes={nodes.shape[0]}, tets={tets.shape[0]}")

coord_elem = element("Lagrange", "tetrahedron", 1, shape=(3,))
domain = dmesh.create_mesh(
    MPI.COMM_WORLD,
    np.asarray(tets, dtype=np.int64),
    coord_elem,
    nodes.astype(np.float64),
)


# ---- Function spaces ------------------------------------------------------

V  = fem.functionspace(domain, ("Lagrange", 1, (3,)))
Q  = fem.functionspace(domain, ("DG", 0))
Qv = fem.functionspace(domain, ("DG", 0, (3,)))


# ---- Per-cell precompute: outward normal + sigmoid g shape ----------------

tdim = domain.topology.dim
domain.topology.create_connectivity(tdim, 0)
cells_to_vertices = domain.topology.connectivity(tdim, 0)
coords = domain.geometry.x
n_cells = domain.topology.index_map(tdim).size_local

centroids = np.zeros((n_cells, 3))
for c in range(n_cells):
    verts = cells_to_vertices.links(c)
    centroids[c] = coords[verts].mean(axis=0)

r_cent = np.linalg.norm(centroids, axis=1)
normals = centroids / np.clip(r_cent, 1e-14, None)[:, None]
y_depth = R - r_cent
g_shape = 1.0 / (1.0 + np.exp(10.0 * (y_depth / T - 1.0)))

n_fun = fem.Function(Qv, name="n")
n_fun.x.array[:] = normals.flatten()
g_fun = fem.Function(Q, name="g")
g_fun.x.array[:] = 1.0


# ---- Pial structure for contact ------------------------------------------

print("Extracting pial surface for self-contact...")
_pial         = pial_surface_triangles(nodes, tets, cortex_mask, R=R)
pial_node_idx = _pial['edges'][:, 0].astype(np.int32)
pial_faces    = pial_node_idx[_pial['faces']].astype(np.int32)
print(f"  pial nodes={pial_node_idx.size}, pial faces={pial_faces.shape[0]}")

r_excl = R_EXCL_FACTOR * MESH_SIZE
print(f"  allowed-pairs mask (r_excl={r_excl:.4f})...")
allowed_pairs = precompute_ref_allowed_pairs(
    nodes, pial_node_idx, pial_faces, r_excl)
n_allowed = int(allowed_pairs.sum())
print(f"  active pairs: {n_allowed}/{allowed_pairs.size} "
      f"({100*n_allowed/allowed_pairs.size:.2f}%)")


# ---- UFL forms (bulk Neo-Hookean + tangential growth) --------------------

u  = fem.Function(V, name="u")
v  = ufl.TestFunction(V)
du = ufl.TrialFunction(V)

I  = ufl.Identity(3)
F  = I + ufl.grad(u)
F_g     = I + (g_fun - 1.0) * (I - ufl.outer(n_fun, n_fun))
F_g_inv = ufl.inv(F_g)
F_e     = F * F_g_inv
J_e     = ufl.det(F_e)
I1      = ufl.tr(F_e.T * F_e)
J23     = J_e ** (-2.0 / 3.0)

mu_ufl = fem.Constant(domain, dolfinx.default_scalar_type(MU))
K_ufl  = fem.Constant(domain, dolfinx.default_scalar_type(K_BULK))
W = (mu_ufl / 2.0) * (I1 * J23 - 3.0) + (K_ufl / 2.0) * (J_e - 1.0) ** 2

Pi = W * ufl.dx
residual_form = ufl.derivative(Pi, u, v)
jacobian_form = ufl.derivative(residual_form, u, du)

F_form = fem.form(residual_form)
J_form = fem.form(jacobian_form)


# ---- Dirichlet BC ---------------------------------------------------------

def on_inner(x):
    r = np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)
    return np.isclose(r, R / 2.0, atol=MESH_SIZE * 0.5)

dofs_inner = fem.locate_dofs_geometrical(V, on_inner)
u_zero = np.zeros(3, dtype=dolfinx.default_scalar_type)
bc = fem.dirichletbc(u_zero, dofs_inner, V)
print(f"  Dirichlet DOFs (inner clamp): {dofs_inner.size}")


# ---- Linear system buffers ------------------------------------------------

A = create_matrix(J_form)
b = create_vector(V)
du_vec = b.copy()


# ---- KSP (HYPRE-preconditioned CG) ---------------------------------------

ksp = PETSc.KSP().create(MPI.COMM_WORLD)
ksp.setOperators(A)
ksp.setType("cg")
ksp.getPC().setType("hypre")
ksp.setTolerances(rtol=1e-8, atol=1e-12, max_it=2000)
ksp.setFromOptions()


# ---- Hand-rolled Newton with contact in residual -------------------------

def newton_solve(verbose: bool = True) -> tuple[bool, int, float]:
    """One continuation step's Newton iteration. Updates u in place."""
    n_dof = V.dofmap.index_map.size_local * V.dofmap.index_map_bs

    for k in range(NEWTON_MAX):
        # --- Assemble bulk residual ---
        with b.localForm() as b_local:
            b_local.set(0.0)
        assemble_vector(b, F_form)

        # --- Add contact contribution (in reference frame, eval at current u) ---
        f_c = pial_contact_force_3d(
            pial_node_idx, pial_faces, allowed_pairs,
            nodes, u.x.array.copy(),
            mesh_spacing=MESH_SIZE, K_bulk=K_BULK, mode=CONTACT_MODE,
        )
        # b after assemble_vector holds +F(u) (the variation δW/δu). Contact
        # is an *external* force pushing nodes apart, so subtract it from
        # the residual we drive to zero: F_total = F_bulk - f_contact.
        b.array_w[:n_dof] -= f_c[:n_dof]

        # --- Lifting + BC on residual ---
        apply_lifting(b, [J_form], bcs=[[bc]], x0=[u.x.petsc_vec], alpha=-1.0)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b, [bc], u.x.petsc_vec, -1.0)

        # --- Convergence check ---
        b_norm = b.norm()
        if verbose:
            print(f"    iter {k:>2d}: ||r||={b_norm:.3e}")
        if b_norm < NEWTON_TOL:
            return True, k, b_norm

        # --- Assemble Jacobian (bulk only — contact omitted intentionally) ---
        A.zeroEntries()
        assemble_matrix(A, J_form, bcs=[bc])
        A.assemble()

        # --- Newton step: K du = -F(u);  u <- u + du, hence u <- u - K^{-1} b ---
        du_vec.set(0.0)
        ksp.solve(b, du_vec)
        u.x.petsc_vec.axpy(-1.0, du_vec)
        u.x.scatter_forward()

    return False, NEWTON_MAX, b_norm


# ---- Continuation ---------------------------------------------------------

step_info: list[dict] = []
g_now = 1.0

print("\n=== Continuation (with self-contact) ===")
while g_now < G_MAX - 1e-12:
    g_next = min(g_now + DG, G_MAX)
    g_fun.x.array[:] = 1.0 + (g_next - 1.0) * g_shape

    t0 = time.perf_counter()
    converged, n_iters, final_res = newton_solve(verbose=False)
    dt = time.perf_counter() - t0
    u_inf = float(np.abs(u.x.array).max())
    tag = "PASS" if converged else "FAIL"
    print(f"  [{tag}] g={g_next:.4f}  iters={n_iters}  ||r||={final_res:.2e}  "
          f"max|u|={u_inf:.4e}  t={dt:.2f}s")
    step_info.append({
        "g": g_next, "iters": n_iters, "converged": converged,
        "max_u": u_inf, "final_res": final_res, "t": dt,
    })
    if not converged:
        print("  Newton failed — aborting.")
        break
    g_now = g_next


# ---- Save final --------------------------------------------------------

out_path = os.path.join(OUT_DIR, "phaseC_final.bp")
with dolfinx.io.VTXWriter(MPI.COMM_WORLD, out_path, [u]) as vtx:
    vtx.write(g_now)
print(f"\nfinal g = {g_now:.4f}, steps = {len(step_info)}")
print(f"Saved {out_path}")
