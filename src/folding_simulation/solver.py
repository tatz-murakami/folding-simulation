# FEM solver: nonlinear static equilibrium with incremental loading.
#
# Responsibilities:
#   - Manage the incremental load loop (ramp growth factor g step by step)
#   - At each step: assemble residual and tangent stiffness, run Newton-Raphson
#   - Apply boundary conditions (symmetry, no rigid body motion)
#   - Return displacement field and deformed mesh at each step
#
# Numerical approach: custom tetrahedral FEM with NumPy/SciPy/Numba.
# No FEniCSx — all assembly is explicit for full control and URG extensibility.
