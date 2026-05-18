"""
DOLFINx install smoke test.

Solves Poisson on a unit square with zero Dirichlet BC and constant source.
Exercises mesh, function space, UFL form, DirichletBC, PETSc solve.
Reports max(|u|), which should be ~0.074 (analytic upper bound for this
problem).
"""

import numpy as np
from mpi4py import MPI
import ufl
import dolfinx
from dolfinx import mesh as dmesh, fem
from dolfinx.fem.petsc import LinearProblem

print(f"dolfinx {dolfinx.__version__}")

domain = dmesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
V = fem.functionspace(domain, ("Lagrange", 1))

u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
f = fem.Constant(domain, dolfinx.default_scalar_type(1.0))
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = ufl.inner(f, v) * ufl.dx


def on_boundary(x):
    return np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0) \
         | np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0)


dofs = fem.locate_dofs_geometrical(V, on_boundary)
bc = fem.dirichletbc(dolfinx.default_scalar_type(0.0), dofs, V)

problem = LinearProblem(
    a, L, bcs=[bc],
    petsc_options={"ksp_type": "cg", "pc_type": "hypre"},
    petsc_options_prefix="smoke_",
)
uh = problem.solve()

u_max = float(uh.x.array.max())
print(f"max(u) = {u_max:.6f}")
expected = 0.07
ok = abs(u_max - expected) < 0.01
print(f"expected ~{expected} → {'PASS' if ok else 'FAIL'}")
