# Growth kinematics.
#
# Phase 1-2 (Tallinen reproduction):
#   - Uniform tangential growth tensor F_g = g*(e1⊗e1 + e2⊗e2) + e3⊗e3
#   - Scalar g ramped from 1.0 to ~1.5 over the simulation
#
# Phase 3 (URG model):
#   - Spatially varying growth field g(x, t) driven by RG fiber density sigma
#   - sigma(x, t) = sigma0(x) / Js(x, t)
#   - Js = local surface area Jacobian (current / reference area)
#   - Local growth rate: dV/dt = k * sigma(x, t)
#   - Growth has both tangential and radial components
