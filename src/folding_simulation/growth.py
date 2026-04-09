"""
Growth kinematics: construction of the growth tensor F_g.

Phase 1-2 (Tallinen reproduction)
----------------------------------
Uniform tangential growth: the cortex expands by factor g in the directions
tangential to the cortical surface.

3D (full):
    F_g = I + (g - 1) * (I - n⊗n)
    Grows in both in-plane tangential directions AND out-of-plane (z).

2D plane-strain:
    F_g = I + (g - 1) * (I - n⊗n - e_z⊗e_z)
    Grows ONLY in the in-plane circumferential direction.

    IMPORTANT: For the plane-strain slab the z-DOFs are constrained to zero.
    If F_g_zz = g (3D form), then the elastic deformation gradient has
    F_e_zz = F_zz / F_g_zz = 1/g — a large spurious compressive strain that
    generates artificial stress and suppresses buckling. The plane-strain form
    sets F_g_zz = 1, so F_e_zz = 1 (no spurious z-stress).

Phase 3 (URG model) — future extension
---------------------------------------
Replace scalar g with a spatially varying field g(x, t) derived from:
    sigma(x, t) = sigma0(x) / Js(x, t)
    dg/dt (x, t) = k * sigma(x, t)
where Js is the local surface area Jacobian.
"""

import numpy as np
from scipy.spatial import cKDTree

_ez = np.array([0.0, 0.0, 1.0])
_ezez = np.outer(_ez, _ez)


def surface_normal_2d(X: np.ndarray) -> np.ndarray:
    """
    Outward surface normal at reference position X for a 2D annular geometry.

    Returns the in-plane radial direction (x-y projection of X, normalised).

    Parameters
    ----------
    X : (3,) reference position vector

    Returns
    -------
    n : (3,) unit outward normal (z-component always 0)
    """
    r = np.array([X[0], X[1], 0.0])
    norm = np.linalg.norm(r)
    if norm < 1e-14:
        return np.array([1.0, 0.0, 0.0])
    return r / norm


def sigmoid_growth_field(
    nodes: np.ndarray,
    elements: np.ndarray,
    pial_xy: np.ndarray,
    T_field: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Compute per-element growth factor using Tallinen's sigmoid profile (Eq. 2):

        g(y) = 1 + alpha / (1 + exp(10 * (y/T - 1)))

    where y is the distance from the pial surface to the element centroid
    (in reference coordinates), and T is the local cortical thickness at
    that pial location.

    g ≈ 1 + alpha at the pial surface (y=0).
    g ≈ 1          deep in white matter (y >> T).

    Parameters
    ----------
    nodes    : (n_nodes, 3) reference coordinates
    elements : (n_elems, 4) connectivity
    pial_xy  : (N, 2) sampled pial surface points (x-y plane)
    T_field  : (N,)   cortical thickness at each pial sample point
    alpha    : growth magnitude (g_max - 1 at pial surface)

    Returns
    -------
    g_field : (n_elems,) growth factor per element
    """
    centroids = nodes[elements].mean(axis=1)[:, :2]   # (n_elems, 2)

    # Find nearest pial surface point for each element centroid
    tree = cKDTree(pial_xy)
    dists, idx = tree.query(centroids)

    y = dists                   # distance from pial surface
    T = T_field[idx]            # local cortical thickness at nearest pial point

    g_field = 1.0 + alpha / (1.0 + np.exp(10.0 * (y / T - 1.0)))
    return g_field


def pial_normals_from_curve(
    nodes: np.ndarray,
    elements: np.ndarray,
    pial_xy: np.ndarray,
    pial_normals_xy: np.ndarray,
) -> np.ndarray:
    """
    Assign each element the outward normal of the nearest pial surface point.

    Replaces the radial-from-origin approximation used in precompute_mesh_data.
    For non-circular geometries (egg, ellipse) this gives the correct growth
    direction — tangential to the true pial surface.

    Parameters
    ----------
    nodes           : (n_nodes, 3) reference coordinates
    elements        : (n_elems, 4) connectivity
    pial_xy         : (N, 2) sampled pial surface points
    pial_normals_xy : (N, 2) outward unit normals at each pial sample point

    Returns
    -------
    normals : (n_elems, 3) outward unit normals (z-component = 0)
    """
    centroids = nodes[elements].mean(axis=1)[:, :2]   # (n_elems, 2)

    tree = cKDTree(pial_xy)
    _, idx = tree.query(centroids)

    n_xy = pial_normals_xy[idx]                       # (n_elems, 2)
    normals = np.zeros((len(elements), 3))
    normals[:, :2] = n_xy
    return normals


def growth_tensor_uniform(g: float, n: np.ndarray, plane_strain: bool = True) -> np.ndarray:
    """
    Growth tensor for uniform tangential growth.

    plane_strain=True  (default, for 2D slab):
        F_g = I + (g - 1) * (I - n⊗n - e_z⊗e_z)
        Grows only in circumferential direction. F_g_zz = 1.

    plane_strain=False (for 3D):
        F_g = I + (g - 1) * (I - n⊗n)
        Grows in both in-plane tangential and out-of-plane directions.

    Parameters
    ----------
    g            : growth factor (1.0 = no growth)
    n            : (3,) unit surface normal
    plane_strain : if True, exclude z-direction from growth

    Returns
    -------
    F_g : (3, 3)
    """
    I = np.eye(3)
    nn = np.outer(n, n)
    if plane_strain:
        F_g = I + (g - 1.0) * (I - nn - _ezez)
    else:
        F_g = I + (g - 1.0) * (I - nn)
    return F_g


def growth_tensor_uniform_batch(
    g: np.ndarray | float,
    normals: np.ndarray,
    plane_strain: bool = True,
) -> np.ndarray:
    """
    Vectorised growth tensor over many quadrature points.

    Parameters
    ----------
    g            : scalar or (N,) array of growth factors
    normals      : (N, 3) unit surface normals
    plane_strain : if True, exclude z-direction from growth

    Returns
    -------
    F_g : (N, 3, 3)
    """
    I = np.eye(3)
    nn = normals[:, :, None] * normals[:, None, :]   # (N, 3, 3)
    g_arr = np.asarray(g)
    if g_arr.ndim == 0:
        dg = float(g_arr) - 1.0
    else:
        dg = (g_arr - 1.0)[:, None, None]

    if plane_strain:
        tangential = I[None] - nn - _ezez[None]
    else:
        tangential = I[None] - nn

    return I[None] + dg * tangential
