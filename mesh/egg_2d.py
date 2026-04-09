"""
Generate a 2D chicken-egg-shaped bilayer mesh for plane-strain cortical folding.

Geometry
--------
The outer (pial) boundary uses the parametric egg curve:

    x(t) = a · cos(t)
    y(t) = b · sin(t) / (1 + c · cos(t))

where:
  a  : half-length (distance from centre to tip along long axis)
  b  : half-width  (maximum width, shifted toward the blunt end)
  c  : asymmetry   (0 = ellipse; ~0.3 = chicken-egg shape)

This gives a genuine chicken-egg cross-section:
  - t=0:  pointed end (right, smaller radius)
  - t=π:  blunt end   (left, larger radius)
  - widest point is offset toward the blunt end

Cortex thickness
----------------
The cortex thickness varies inversely with curvature:
    t(θ) = t_mean · (κ_mean / κ(θ))^alpha

Curvature and inward normals are computed numerically from the sampled curve.

Strategy
--------
1. Sample N points on each boundary (pial, mid, inner) using the egg curve.
2. Define domain boundaries in Gmsh as closed splines; label physical groups.
3. Extrude 2D triangular mesh to a thin 3D slab in Python.
4. Classify elements using Gmsh physical group tags (exact, no interpolation).
5. Fix DOFs: inner boundary nodes (all DOFs) + all z-DOFs (plane-strain).
"""

import numpy as np
import gmsh
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Egg curve geometry (numerical — avoids complex analytical derivatives)
# ---------------------------------------------------------------------------

def egg_curve(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    Parametric chicken-egg curve.

    x(t) = a·cos(t)
    y(t) = b·sin(t) / (1 + c·cos(t))

    t=0  → pointed end (right); t=π → blunt end (left).

    Parameters
    ----------
    t : (N,) parameter values in [0, 2π)
    a : half-length
    b : half-width
    c : asymmetry ∈ [0, 0.5); 0 = ellipse, 0.3 = chicken egg

    Returns
    -------
    xy : (N, 2)
    """
    x = a * np.cos(t)
    y = b * np.sin(t) / (1.0 + c * np.cos(t))
    return np.column_stack([x, y])


def _curve_geometry(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute inward unit normals and curvature from sampled curve points.

    Uses central finite differences on the closed curve.

    Parameters
    ----------
    xy : (N, 2) closed curve (first ≈ last point omitted — periodic)

    Returns
    -------
    n_in  : (N, 2) inward unit normals
    kappa : (N,)   curvature (always positive for convex egg)
    """
    N = len(xy)
    # Periodic indexing
    xp = np.roll(xy, -1, axis=0)   # next point
    xm = np.roll(xy,  1, axis=0)   # previous point

    # First derivatives (central difference)
    d1 = xp - xm                              # (N, 2)
    # Second derivatives
    d2 = xp - 2 * xy + xm                     # (N, 2)

    # Speed
    speed = np.linalg.norm(d1, axis=1)        # (N,)

    # Signed curvature κ = (x'y'' - y'x'') / |T|³
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    kappa = cross / speed**3                  # (N,)
    kappa = np.abs(kappa)                     # always positive for convex shape

    # Outward normal: rotate tangent d1 by -90° (right of direction of travel)
    # For a CCW curve, outward = (d1_y, -d1_x) / speed
    nx_out =  d1[:, 1] / speed
    ny_out = -d1[:, 0] / speed

    # Check sign: outward should point away from centroid
    cx, cy = xy.mean(axis=0)
    to_centroid = np.column_stack([cx - xy[:, 0], cy - xy[:, 1]])
    dot = nx_out * to_centroid[:, 0] + ny_out * to_centroid[:, 1]
    if dot.mean() > 0:
        # Normals point inward — flip
        nx_out, ny_out = -nx_out, -ny_out

    n_in = np.column_stack([-nx_out, -ny_out])
    return n_in, kappa


def mid_curve(
    xy_outer: np.ndarray,
    t_mean: float,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Cortex-core interface: pial surface offset inward by t(θ).

    t = t_mean · (κ_mean / κ)^alpha, clamped to [0.3, 3] × t_mean.

    Parameters
    ----------
    xy_outer : (N, 2) pial surface points
    t_mean   : mean cortex thickness
    alpha    : curvature-thickness exponent

    Returns
    -------
    xy_mid : (N, 2)
    """
    from scipy.ndimage import gaussian_filter1d
    n_in, kappa = _curve_geometry(xy_outer)
    # Smooth kappa to remove the numerical zero at the symmetric tip
    # (central finite difference cancels at the pointed end)
    kappa = gaussian_filter1d(kappa, sigma=4, mode='wrap')
    kappa_mean = kappa.mean()
    t = t_mean * (kappa / kappa_mean) ** alpha
    # Cap at local radius of curvature to prevent mid-surface self-intersection
    r_curvature = 1.0 / np.maximum(kappa, 1e-6)
    t = np.clip(t, 0.3 * t_mean, np.minimum(1.5 * t_mean, 0.4 * r_curvature))
    return xy_outer + t[:, None] * n_in


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(
    a: float = 1.0,
    b: float = 0.72,
    c: float = 0.22,
    t_mean: float = 0.1,
    alpha: float = 0.5,
    inner_fraction: float = 0.55,
    lc_core: float = 0.05,
    lc_cortex: float = 0.025,
    n_boundary: int = 120,
    thickness: float = 0.01,
    mesh_file: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a 2D chicken-egg bilayer mesh extruded to a thin 3D slab.

    Parameters
    ----------
    a              : half-length of egg (long axis)
    b              : half-width of egg
    c              : asymmetry (0=ellipse, 0.30=chicken egg)
    t_mean         : mean cortex thickness
    alpha          : curvature-thickness exponent (0=uniform, 0.5=moderate)
    inner_fraction : inner fixed boundary as fraction of mean mid-surface radius
    lc_core        : mesh size in core
    lc_cortex      : mesh size in cortex
    n_boundary     : sample points per boundary spline
    thickness      : z-extrusion depth (plane-strain slab)
    mesh_file      : if given, save mesh to this .npz file

    Returns
    -------
    nodes       : (n_nodes, 3)
    elements    : (n_elems, 4)   linear tetrahedra
    cortex_mask : (n_elems,) bool
    fixed_dofs  : (n_fixed,)  DOF indices with u=0
    """
    t_param = np.linspace(0, 2 * np.pi, n_boundary, endpoint=False)

    xy_outer = egg_curve(t_param, a, b, c)
    xy_mid   = mid_curve(xy_outer, t_mean, alpha)

    # Inner fixed boundary: uniformly scaled-down mid-surface
    r_mid_mean = np.sqrt(xy_mid[:, 0]**2 + xy_mid[:, 1]**2).mean()
    scale = inner_fraction * (a + b) / 2.0 / r_mid_mean
    xy_inner = xy_mid * scale

    triangles, nodes_2d, elem_tags = _gmsh_egg(
        xy_outer, xy_mid, xy_inner, lc_core, lc_cortex
    )

    nodes, elements, elem_tags_3d = _extrude(nodes_2d, triangles, thickness, elem_tags)
    cortex_mask = elem_tags_3d == 2    # physical group 2 = cortex
    fixed_dofs  = _fixed_dofs(nodes, xy_inner, lc_core)

    # Pial surface geometry for sigmoid growth and true surface normals
    n_in, kappa = _curve_geometry(xy_outer)
    pial_normals_xy = -n_in          # outward = negation of inward
    T_field = np.linalg.norm(xy_outer - xy_mid, axis=1)   # local cortical thickness

    if mesh_file is not None:
        np.savez_compressed(
            mesh_file,
            nodes=nodes, elements=elements,
            cortex_mask=cortex_mask, fixed_dofs=fixed_dofs,
        )

    return nodes, elements, cortex_mask, fixed_dofs, xy_outer, pial_normals_xy, T_field


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _gmsh_egg(
    xy_outer: np.ndarray,
    xy_mid: np.ndarray,
    xy_inner: np.ndarray,
    lc_core: float,
    lc_cortex: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mesh three closed spline boundaries; return triangles, nodes, elem tags."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("egg_2d")

    def add_closed_spline(xy: np.ndarray, lc: float) -> int:
        pts = [gmsh.model.geo.addPoint(float(x), float(y), 0.0, lc)
               for x, y in xy]
        spline = gmsh.model.geo.addSpline(pts + [pts[0]])
        return gmsh.model.geo.addCurveLoop([spline])

    cl_outer = add_closed_spline(xy_outer, lc_cortex)
    cl_mid   = add_closed_spline(xy_mid,   lc_core)
    cl_inner = add_closed_spline(xy_inner, lc_core)

    surf_cortex = gmsh.model.geo.addPlaneSurface([cl_outer, cl_mid])
    surf_core   = gmsh.model.geo.addPlaneSurface([cl_mid,   cl_inner])

    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [surf_core],   tag=1, name="core")
    gmsh.model.addPhysicalGroup(2, [surf_cortex], tag=2, name="cortex")
    gmsh.model.mesh.generate(2)

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    nodes_2d = coords[:, :2].copy()

    triangles = []
    elem_tags = []
    for dim, surf_tag in gmsh.model.getEntities(dim=2):
        phys_tags = gmsh.model.getPhysicalGroupsForEntity(dim, surf_tag)
        ptag = int(phys_tags[0]) if len(phys_tags) > 0 else 0
        etypes, _, econns = gmsh.model.mesh.getElements(dim=2, tag=surf_tag)
        for et, econn in zip(etypes, econns):
            if et == 2:
                econn = econn.reshape(-1, 3)
                for conn in econn:
                    triangles.append([tag_to_idx[int(t)] for t in conn])
                    elem_tags.append(ptag)

    gmsh.finalize()
    return np.array(triangles, dtype=int), nodes_2d, np.array(elem_tags, dtype=int)


def _extrude(
    nodes_2d: np.ndarray,
    triangles: np.ndarray,
    thickness: float,
    elem_tags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrude 2D triangular mesh to thin 3D slab; replicate elem_tags."""
    n = len(nodes_2d)
    nodes = np.vstack([
        np.hstack([nodes_2d, np.zeros((n, 1))]),
        np.hstack([nodes_2d, np.full((n, 1), thickness)]),
    ])
    elements = []
    elem_tags_3d = []
    for (a, b, c), tag in zip(triangles, elem_tags):
        d, e, f = a + n, b + n, c + n
        elements += [[a, b, c, e], [a, c, e, f], [a, e, f, d]]
        elem_tags_3d += [tag, tag, tag]

    elements = np.array(elements, dtype=int)
    elem_tags_3d = np.array(elem_tags_3d, dtype=int)
    elements = _fix_orientations(nodes, elements)
    return nodes, elements, elem_tags_3d


def _fix_orientations(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    X = nodes[elements]
    e1 = X[:, 1] - X[:, 0]
    e2 = X[:, 2] - X[:, 0]
    e3 = X[:, 3] - X[:, 0]
    det = (e1 * np.cross(e2, e3)).sum(axis=1)
    neg = det < 0
    if neg.any():
        elements[neg, 0], elements[neg, 1] = elements[neg, 1].copy(), elements[neg, 0].copy()
    return elements


def _fixed_dofs(
    nodes: np.ndarray,
    xy_inner: np.ndarray,
    lc_core: float,
) -> np.ndarray:
    n_nodes = len(nodes)
    xy_nodes = nodes[:, :2]

    diffs = np.diff(xy_inner, axis=0, append=xy_inner[:1])
    boundary_spacing = np.mean(np.linalg.norm(diffs, axis=1))
    tol = 1.5 * max(boundary_spacing, lc_core)

    tree = cKDTree(xy_inner)
    dists, _ = tree.query(xy_nodes)
    inner = np.where(dists < tol)[0]

    inner_dofs = np.array([3*i + d for i in inner for d in range(3)], dtype=int)
    z_dofs = np.arange(2, n_nodes * 3, 3, dtype=int)
    return np.unique(np.concatenate([inner_dofs, z_dofs]))
