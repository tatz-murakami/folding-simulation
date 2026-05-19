"""
Neo-Hookean hyperelastic constitutive model — Tallinen 2014 form (Eq. 1).

Strain energy density (volumetric-deviatoric split):
    W = mu/2 * (I1 * J^{-2/3} - 3) + K/2 * (J - 1)^2

where:
    F_e  : elastic deformation gradient (3x3)
    I1   : tr(F_e F_e^T) = ||F_e||_F^2
    J    : det(F_e)
    mu   : shear modulus
    K    : bulk modulus  (2D: K=1000mu, 3D: K=5mu)
    lam  : first Lame parameter = K - 2*mu/3  (stored; K recovered as lam + 2*mu/3)

First Piola-Kirchhoff stress  P = dW/dF_e:
    P = c1*F + c2*F^{-T}
    where  c1 = mu*J^{-2/3}
           c2 = K*(J-1)*J - c1*I1/3      (raw I1; see "Note" below)

This form satisfies W=0 and P=0 at F_e=I (stress-free reference).

Note: the analytic chain rule ∂W/∂F produces *one* factor of J^{-2/3}
in the deviatoric c2 term, not two. An earlier version of this code
used I1bar = I1·J^{-2/3} in c2 (and c3 in the tangent), giving an
extra factor of J^{-2/3} that vanishes at J=1 but caused ~7% error
in the deviatoric stress at J≈1.5. FD-validated post-fix.

Outputs
-------
- First Piola-Kirchhoff stress:  P = dW/dF_e  (3x3)
- Material tangent stiffness:    A = dP/dF_e  (3x3x3x3)
"""

import numpy as np


def lame_parameters(mu: float, nu: float) -> tuple[float, float]:
    """Convert shear modulus and Poisson ratio to Lame parameters (mu, lam)."""
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    return mu, lam


def lame_from_bulk(mu: float, K: float) -> tuple[float, float]:
    """
    Convert shear modulus and bulk modulus to Lame parameters (mu, lam).

    K = lam + 2*mu/3  →  lam = K - 2*mu/3

    Use this to match Tallinen's compressibility:
      2D: K = 1000*mu  (nearly incompressible, ν ≈ 0.4995)
      3D: K = 5*mu     (modest compressibility, ν ≈ 0.40)
    """
    lam = K - 2.0 * mu / 3.0
    return mu, lam


def pk1_stress(F_e: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """
    First Piola-Kirchhoff stress P = dW/dF_e for Tallinen Neo-Hookean (Eq. 1).

    W = mu/2 * (I1*J^{-2/3} - 3) + K/2 * (J-1)^2

    P = c1*F + c2*F^{-T}
    where  c1 = mu*J^{-2/3}
           c2 = K*(J-1)*J - c1*I1/3       (raw I1, NOT I1·J^{-2/3})
           I1 = Tr(F F^T)
           K  = lam + 2*mu/3

    Parameters
    ----------
    F_e : (3, 3) elastic deformation gradient
    mu  : shear modulus
    lam : first Lame parameter (K = lam + 2*mu/3)

    Returns
    -------
    P : (3, 3) first Piola-Kirchhoff stress

    Raises
    ------
    ValueError if det(F_e) <= 0
    """
    J = np.linalg.det(F_e)
    if J <= 0:
        raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
    K     = lam + 2.0 * mu / 3.0
    J23   = J ** (-2.0 / 3.0)
    I1    = np.sum(F_e * F_e)
    c1    = mu * J23
    c2    = K * (J - 1.0) * J - c1 * I1 / 3.0
    F_invT = np.linalg.inv(F_e).T
    return c1 * F_e + c2 * F_invT


def material_tangent(F_e: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """
    Material tangent A[i,j,k,l] = dP[i,j]/dF[k,l] for Tallinen Neo-Hookean.

    With P = c1*F + c2*F^{-T}, c1 = mu*J^{-2/3}, c2 = K*(J-1)*J - c1*I1/3:

    A[i,j,k,l] =
        c1 * delta_ik * delta_jl
      - 2*c1/3 * (F[i,j]*F^{-T}[k,l] + F^{-T}[i,j]*F[k,l])
      + c3 * F^{-T}[i,j] * F^{-T}[k,l]
      - c2 * F^{-1}[j,k] * F^{-1}[l,i]

    where c3 = K*(2J-1)*J + 2*c1*I1/9   (raw I1, see pk1_stress note)

    Reduces to lambda*I_ij*I_kl + mu*(I_ik*I_jl + I_il*I_jk) at F=I. ✓

    Parameters
    ----------
    F_e : (3, 3) elastic deformation gradient
    mu  : shear modulus
    lam : first Lame parameter (K = lam + 2*mu/3)

    Returns
    -------
    A : (3, 3, 3, 3) material tangent
    """
    J = np.linalg.det(F_e)
    if J <= 0:
        raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
    K     = lam + 2.0 * mu / 3.0
    J23   = J ** (-2.0 / 3.0)
    I1    = np.sum(F_e * F_e)
    c1    = mu * J23
    c2    = K * (J - 1.0) * J - c1 * I1 / 3.0
    c3    = K * (2.0 * J - 1.0) * J + 2.0 * c1 * I1 / 9.0
    F_inv  = np.linalg.inv(F_e)
    F_invT = F_inv.T

    A  = c1 * np.einsum('ik,jl->ijkl', np.eye(3), np.eye(3))
    A -= 2.0 * c1 / 3.0 * (np.einsum('ij,kl->ijkl', F_e, F_invT) +
                             np.einsum('ij,kl->ijkl', F_invT, F_e))
    A += c3 * np.einsum('ij,kl->ijkl', F_invT, F_invT)
    A -= c2 * np.einsum('jk,li->ijkl', F_inv, F_inv)

    return A


def strain_energy_density(F_e: np.ndarray, mu: float, lam: float) -> float:
    """
    Tallinen Neo-Hookean strain energy density W(F_e).

    W = mu/2 * (I1*J^{-2/3} - 3) + K/2 * (J - 1)^2
    """
    J = np.linalg.det(F_e)
    if J <= 0:
        raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
    K = lam + 2.0 * mu / 3.0
    J23 = J ** (-2.0 / 3.0)
    I1 = np.sum(F_e * F_e)
    return 0.5 * mu * (I1 * J23 - 3.0) + 0.5 * K * (J - 1.0) ** 2
