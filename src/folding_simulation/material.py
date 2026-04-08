"""
Neo-Hookean hyperelastic constitutive model.

Strain energy density (compressible Neo-Hookean, Ogden form):
    W = mu/2 * (I1 - 3) - mu * ln(J) + lam/2 * ln(J)^2

where:
    F_e  : elastic deformation gradient (3x3)
    C_e  : right Cauchy-Green tensor = F_e^T F_e
    I1   : tr(C_e)
    J    : det(F_e)
    mu   : shear modulus
    lam  : first Lame parameter = 2*mu*nu / (1 - 2*nu)

This form satisfies W=0 and P=0 at F_e=I (stress-free reference).

Outputs
-------
- First Piola-Kirchhoff stress:  P = dW/dF_e  (3x3)
- Material tangent stiffness:    A = dP/dF_e  (3x3x3x3), i.e. A[i,j,k,l] = d P[i,j] / d F[k,l]
"""

import numpy as np


def lame_parameters(mu: float, nu: float) -> tuple[float, float]:
    """Convert shear modulus and Poisson ratio to Lame parameters (mu, lam)."""
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    return mu, lam


def pk1_stress(F_e: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """
    First Piola-Kirchhoff stress P = dW/dF_e for compressible Neo-Hookean.

    Parameters
    ----------
    F_e : (3, 3) elastic deformation gradient
    mu  : shear modulus
    lam : first Lame parameter

    Returns
    -------
    P : (3, 3) first Piola-Kirchhoff stress

    Raises
    ------
    ValueError if det(F_e) <= 0 (inverted or degenerate element)
    """
    J = np.linalg.det(F_e)
    if J <= 0:
        raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
    F_inv_T = np.linalg.inv(F_e).T
    # P = mu * (F_e - F^{-T}) + lam * ln(J) * F^{-T}
    P = mu * (F_e - F_inv_T) + lam * np.log(J) * F_inv_T
    return P


def material_tangent(F_e: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """
    Material tangent stiffness A[i,j,k,l] = dP[i,j]/dF[k,l].

    Uses the closed-form expression for compressible Neo-Hookean:
        A = mu * (delta_ik * delta_jl)
          + (mu - lam * ln(J)) * F^{-T}_{ij} * F^{-1}_{lk}
          + lam * F^{-T}_{ij} * F^{-T}_{kl}   [Note: this is outer product of F^{-T} rows]

    Equivalently in index form:
        A[i,j,k,l] = mu * delta_ik * delta_jl
                    + (mu - lam*lnJ) * F_inv[l,j] * F_inv[j, ...] ...

    We compute it explicitly via loops (3x3x3x3 = 81 entries, negligible cost).

    Parameters
    ----------
    F_e : (3, 3) elastic deformation gradient
    mu  : shear modulus
    lam : first Lame parameter

    Returns
    -------
    A : (3, 3, 3, 3) material tangent
    """
    J = np.linalg.det(F_e)
    if J <= 0:
        raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
    lnJ = np.log(J)
    F_inv = np.linalg.inv(F_e)   # F^{-1}[i,j]
    F_invT = F_inv.T              # F^{-T}[i,j] = F^{-1}[j,i]

    # Closed-form tangent derived from P[i,j] = mu*F[i,j] + (lam*lnJ - mu)*F^{-T}[i,j]:
    #
    #   A[i,j,k,l] = mu * delta_ik * delta_jl
    #              + (mu - lam*lnJ) * F^{-1}[j,k] * F^{-1}[l,i]
    #              + lam * F^{-T}[i,j] * F^{-T}[k,l]
    #
    # The second term comes from d(F^{-T}[i,j])/dF[k,l] = -F^{-1}[j,k]*F^{-1}[l,i]
    # Note: F^{-1}[j,k] = F^{-T}[k,j]  and  F^{-1}[l,i] = F^{-T}[i,l]

    # Build using einsum for correctness and speed
    # Term 1: mu * delta_ik * delta_jl
    A = mu * np.einsum('ik,jl->ijkl', np.eye(3), np.eye(3))
    # Term 2: (mu - lam*lnJ) * F_inv[j,k] * F_inv[l,i]
    A += (mu - lam * lnJ) * np.einsum('jk,li->ijkl', F_inv, F_inv)
    # Term 3: lam * F_invT[i,j] * F_invT[k,l]
    A += lam * np.einsum('ij,kl->ijkl', F_invT, F_invT)

    return A
