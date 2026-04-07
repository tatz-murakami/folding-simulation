# Neo-Hookean hyperelastic constitutive model.
#
# Responsibilities:
#   - Compute strain energy density W(F_e)
#   - Compute first Piola-Kirchhoff stress P = dW/dF_e
#   - Compute material tangent stiffness dP/dF_e (for Newton-Raphson)
#
# Both cortex and subcortical core use the same model with different parameters
# (shear modulus mu, Poisson ratio nu).
