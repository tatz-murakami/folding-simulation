"""
Neo-Hookean hyperelastic constitutive model — Tallinen 2014 form (Eq. 1).

Two model variants are selectable via ``model=``:

- ``'tallinen'`` (default, paper-faithful):
    W = mu/2 * (I1 * J^{-2/3} - 3) + K/2 * (J - 1)^2
  J^{-2/3} diverges as J → 0+, so the energy is undefined at J ≤ 0
  and the call raises on inversion.

- ``'tallinen_invertible'`` (Stomakhin 2012; cited as ref [4] in
  Tallinen 2016 NPhys SI for the "inversion handling" of growing
  brain matter):
    W = mu/2 * (I1 * |J|^{-2/3} - 3) + K/2 * (|J| - 1)^2
  Equivalent to Tallinen for J > 0. For J ≤ 0, the closed-form
  |J|-substitution gives a finite stress that drives elements back
  toward J > 0. The |J|^{-2/3} singularity at J = 0 is regularised
  by a C¹ polynomial for |J| < J_MIN_INVERTIBLE.

  For Tallinen's invariant-only energy, the SVD-based Stomakhin
  algorithm collapses to this closed form: the sign(σ₃) flip in
  the rotate-back step cancels with the 1/J in F^{-T}.

Common parameters:
    F_e  : elastic deformation gradient (3x3)
    I1   : tr(F_e F_e^T) = ||F_e||_F^2
    J    : det(F_e)
    mu   : shear modulus
    K    : bulk modulus  (2D: K=1000mu, 3D: K=5mu)
    lam  : first Lame parameter = K - 2*mu/3

Tallinen PK1  P = dW/dF_e:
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
- Material tangent stiffness:    A = dP/dF_e  (3x3x3x3) — Tallinen only.
"""

import numpy as np


# ---- Model identifiers --------------------------------------------------

MODEL_TALLINEN             = 0
MODEL_TALLINEN_INVERTIBLE  = 1

_MODEL_NAME_TO_INT = {
    'tallinen':             MODEL_TALLINEN,
    'tallinen_invertible':  MODEL_TALLINEN_INVERTIBLE,
}

# Regularisation threshold for the Stomakhin |J|^{-2/3} term: below
# |J| = J_MIN_INVERTIBLE the isochoric prefactor switches to a C¹
# polynomial so it stays bounded across J = 0. 0.05 is small enough
# that no normal element rests there, large enough to keep the
# polynomial coefficients well-conditioned.
J_MIN_INVERTIBLE = 0.05


def material_model_int(model) -> int:
    """Normalise a model identifier (str name or int code) to its int code."""
    if isinstance(model, (int, np.integer)):
        code = int(model)
        if code not in (MODEL_TALLINEN, MODEL_TALLINEN_INVERTIBLE):
            raise ValueError(f"Unknown material model code: {code}")
        return code
    key = str(model).lower()
    if key not in _MODEL_NAME_TO_INT:
        raise ValueError(
            f"Unknown material model {model!r}; expected one of "
            f"{sorted(_MODEL_NAME_TO_INT)}.")
    return _MODEL_NAME_TO_INT[key]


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


def pk1_stress(F_e: np.ndarray, mu: float, lam: float,
               model='tallinen') -> np.ndarray:
    """
    First Piola-Kirchhoff stress P = dW/dF_e.

    Two variants selectable via ``model``:

    - ``'tallinen'`` (default):
          c1 = mu*J^{-2/3}
          c2 = K*(J-1)*J - c1*I1/3       (raw I1, NOT I1·J^{-2/3})
          K  = lam + 2*mu/3
          Raises if det(F_e) <= 0.

    - ``'tallinen_invertible'``: Stomakhin |J|-extension (Tallinen
      2016 NPhys SI ref [4]).
          c1 = mu*|J|^{-2/3}        (C¹-regularised for |J| < J_MIN)
          c2 = K*(|J|-1)*|J| + c2_iso_reg
      Never raises on J ≤ 0; produces a finite restoring stress.

    Parameters
    ----------
    F_e   : (3, 3) elastic deformation gradient
    mu    : shear modulus
    lam   : first Lame parameter (K = lam + 2*mu/3)
    model : 'tallinen' (default) or 'tallinen_invertible'

    Returns
    -------
    P : (3, 3) first Piola-Kirchhoff stress
    """
    m = material_model_int(model)
    J = np.linalg.det(F_e)
    K = lam + 2.0 * mu / 3.0
    I1 = np.sum(F_e * F_e)

    if m == MODEL_TALLINEN:
        if J <= 0:
            raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
        J23 = J ** (-2.0 / 3.0)
        c1  = mu * J23
        c2  = K * (J - 1.0) * J - c1 * I1 / 3.0
    else:  # MODEL_TALLINEN_INVERTIBLE
        aJ = abs(J)
        Jm = J_MIN_INVERTIBLE
        if aJ >= Jm:
            # Standard region. c2_iso reduces to -c1·I1/3 (same identity
            # that holds for tallinen at J>0, with J → |J| throughout).
            f_J     = aJ ** (-2.0 / 3.0)
            c1      = mu * f_J
            c2_iso  = -c1 * I1 / 3.0
        else:
            # C¹ polynomial regularisation:
            #   f(J)    = (4/3)·Jm^{-2/3} − (1/3)·Jm^{-8/3}·J²
            #   df/dJ   = −(2/3)·Jm^{-8/3}·J
            #   c2_iso  = (μ/2)·I_C·(df/dJ)·J  =  −(μ/3)·I_C·Jm^{-8/3}·J²
            # Continuous with the standard branch at |J| = Jm.
            Jm23   = Jm ** (-2.0 / 3.0)
            Jm83   = Jm ** (-8.0 / 3.0)
            f_J    = (4.0 / 3.0) * Jm23 - (1.0 / 3.0) * Jm83 * J * J
            c1     = mu * f_J
            c2_iso = -(mu / 3.0) * I1 * Jm83 * J * J
        c2 = K * (aJ - 1.0) * aJ + c2_iso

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


def strain_energy_density(F_e: np.ndarray, mu: float, lam: float,
                          model='tallinen') -> float:
    """
    Neo-Hookean strain energy density W(F_e).

    - ``'tallinen'``:             W = mu/2·(I1·J^{-2/3} − 3) + K/2·(J−1)²
    - ``'tallinen_invertible'``:  W = mu/2·(I1·f(J) − 3)    + K/2·(|J|−1)²
      with f(J) = |J|^{-2/3} regularised by a C¹ polynomial below
      |J| = J_MIN_INVERTIBLE.
    """
    m = material_model_int(model)
    J  = np.linalg.det(F_e)
    K  = lam + 2.0 * mu / 3.0
    I1 = np.sum(F_e * F_e)

    if m == MODEL_TALLINEN:
        if J <= 0:
            raise ValueError(f"Element inversion detected: det(F_e) = {J:.6f} <= 0")
        J23 = J ** (-2.0 / 3.0)
        return 0.5 * mu * (I1 * J23 - 3.0) + 0.5 * K * (J - 1.0) ** 2

    # MODEL_TALLINEN_INVERTIBLE
    aJ = abs(J)
    Jm = J_MIN_INVERTIBLE
    if aJ >= Jm:
        f_J = aJ ** (-2.0 / 3.0)
    else:
        Jm23 = Jm ** (-2.0 / 3.0)
        Jm83 = Jm ** (-8.0 / 3.0)
        f_J  = (4.0 / 3.0) * Jm23 - (1.0 / 3.0) * Jm83 * J * J
    return 0.5 * mu * (I1 * f_J - 3.0) + 0.5 * K * (aJ - 1.0) ** 2
