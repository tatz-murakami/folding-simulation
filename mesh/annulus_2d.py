"""
Generate a 2D annular bilayer mesh for plane-strain cortical folding simulation.

Strategy
--------
1. Use Gmsh to generate a quality 2D triangular mesh of the annulus (x-y plane).
2. Extrude the mesh in Python: duplicate nodes at z=thickness, split each
   triangle into 3 tetrahedra. This gives full control over element quality.
3. Classify elements as cortex or core using centroid radius.
4. Fix DOFs:
   - Inner boundary nodes: all 3 DOFs (x, y, z) — prevents rigid body motion
   - ALL nodes: z-DOF — enforces plane-strain (no out-of-plane displacement)

Geometry
--------
  r_inner : inner radius of core       (fixed boundary)
  r_mid   : cortex-core interface
  r_outer : outer (pial) surface
"""

import numpy as np
import gmsh


def generate(
    r_inner: float = 0.6,
    r_mid: float = 0.9,
    r_outer: float = 1.0,
    lc_core: float = 0.04,
    lc_cortex: float = 0.02,
    thickness: float = 0.01,
    mesh_file: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate 2D annular bilayer mesh extruded to a thin 3D slab.

    Parameters
    ----------
    r_inner   : inner radius of core
    r_mid     : cortex-core interface radius
    r_outer   : outer (pial) surface radius
    lc_core   : characteristic element size in core
    lc_cortex : characteristic element size in cortex
    thickness : z-extrusion depth (thin slab for plane-strain)
    mesh_file : if given, save nodes/elements to this .npz file

    Returns
    -------
    nodes       : (n_nodes, 3)
    elements    : (n_elems, 4)   linear tetrahedra
    cortex_mask : (n_elems,) bool
    fixed_dofs  : (n_fixed,)  DOF indices with u=0
    """
    triangles, nodes_2d = _gmsh_annulus(r_inner, r_mid, r_outer, lc_core, lc_cortex)
    nodes, elements = _extrude(nodes_2d, triangles, thickness)
    cortex_mask = _classify(nodes, elements, r_mid)
    fixed_dofs = _fixed_dofs(nodes, r_inner)

    if mesh_file is not None:
        np.savez_compressed(
            mesh_file,
            nodes=nodes,
            elements=elements,
            cortex_mask=cortex_mask,
            fixed_dofs=fixed_dofs,
        )

    return nodes, elements, cortex_mask, fixed_dofs


def load(mesh_file: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a mesh previously saved by generate()."""
    data = np.load(mesh_file)
    return data["nodes"], data["elements"], data["cortex_mask"], data["fixed_dofs"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _gmsh_annulus(
    r_inner: float,
    r_mid: float,
    r_outer: float,
    lc_core: float,
    lc_cortex: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a 2D triangular mesh of the annulus using Gmsh.

    Returns
    -------
    triangles : (n_tri, 3) node indices (CCW orientation from +z)
    nodes_2d  : (n_nodes, 2) x-y coordinates
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("annulus_2d")

    origin = gmsh.model.geo.addPoint(0, 0, 0, lc_core)

    def ring_points(r, lc):
        return [
            gmsh.model.geo.addPoint(r, 0, 0, lc),
            gmsh.model.geo.addPoint(0, r, 0, lc),
            gmsh.model.geo.addPoint(-r, 0, 0, lc),
            gmsh.model.geo.addPoint(0, -r, 0, lc),
        ]

    def ring_arcs(pts):
        return [
            gmsh.model.geo.addCircleArc(pts[i], origin, pts[(i+1) % 4])
            for i in range(4)
        ]

    p_inner = ring_points(r_inner, lc_core)
    p_mid   = ring_points(r_mid,   lc_core)
    p_outer = ring_points(r_outer, lc_cortex)

    arcs_inner = ring_arcs(p_inner)
    arcs_mid   = ring_arcs(p_mid)
    arcs_outer = ring_arcs(p_outer)

    radials_im = [gmsh.model.geo.addLine(p_inner[i], p_mid[i])   for i in range(4)]
    radials_mo = [gmsh.model.geo.addLine(p_mid[i],   p_outer[i]) for i in range(4)]

    def quad_surface(arc_inner, radial_left, arc_mid, radial_right):
        cl = gmsh.model.geo.addCurveLoop([
            arc_inner, radial_left, -arc_mid, -radial_right,
        ])
        return gmsh.model.geo.addPlaneSurface([cl])

    core_surfs   = [quad_surface(arcs_inner[i], radials_im[(i+1)%4], arcs_mid[i],   radials_im[i]) for i in range(4)]
    cortex_surfs = [quad_surface(arcs_mid[i],   radials_mo[(i+1)%4], arcs_outer[i], radials_mo[i]) for i in range(4)]

    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, core_surfs,   tag=1, name="core")
    gmsh.model.addPhysicalGroup(2, cortex_surfs, tag=2, name="cortex")
    gmsh.model.mesh.generate(2)

    # Extract nodes
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    nodes_2d = coords[:, :2].copy()

    # Extract triangles (element type 2 = linear triangle)
    triangles = []
    for dim, tag in gmsh.model.getEntities(dim=2):
        etypes, _, econns = gmsh.model.mesh.getElements(dim=2, tag=tag)
        for et, econn in zip(etypes, econns):
            if et == 2:
                econn = econn.reshape(-1, 3)
                for conn in econn:
                    triangles.append([tag_to_idx[int(t)] for t in conn])

    gmsh.finalize()
    return np.array(triangles, dtype=int), nodes_2d


def _extrude(
    nodes_2d: np.ndarray,
    triangles: np.ndarray,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extrude a 2D triangular mesh into a 3D slab of tetrahedra.

    Each triangle (a, b, c) at z=0 paired with (d=a+n, e=b+n, f=c+n) at z=h
    is split into 3 tetrahedra using the standard decomposition:
        Tet 1: (a, b, c, e)
        Tet 2: (a, c, e, f)
        Tet 3: (a, e, f, d)

    This decomposition is consistent (no gaps or overlaps) and preserves
    positive Jacobians for CCW-oriented triangles viewed from +z.

    Parameters
    ----------
    nodes_2d  : (n, 2) x-y coordinates
    triangles : (m, 3) triangular connectivity (CCW)
    thickness : extrusion depth in z

    Returns
    -------
    nodes    : (2n, 3)
    elements : (3m, 4)
    """
    n = len(nodes_2d)
    z_bot = np.zeros((n, 1))
    z_top = np.full((n, 1), thickness)
    nodes = np.vstack([
        np.hstack([nodes_2d, z_bot]),
        np.hstack([nodes_2d, z_top]),
    ])

    elements = []
    for a, b, c in triangles:
        d, e, f = a + n, b + n, c + n
        elements.append([a, b, c, e])
        elements.append([a, c, e, f])
        elements.append([a, e, f, d])
    elements = np.array(elements, dtype=int)

    # Verify no negative-volume elements (swap nodes 0,1 of any inverted tet)
    elements = _fix_orientations(nodes, elements)

    return nodes, elements


def _fix_orientations(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Ensure all tetrahedra have positive Jacobian (flip if not)."""
    X = nodes[elements]          # (n_elems, 4, 3)
    e1 = X[:, 1] - X[:, 0]
    e2 = X[:, 2] - X[:, 0]
    e3 = X[:, 3] - X[:, 0]
    # det of [e1, e2, e3] as columns
    det = (e1 * np.cross(e2, e3)).sum(axis=1)
    neg = det < 0
    if neg.any():
        # Swap nodes 0 and 1 to flip orientation
        elements[neg, 0], elements[neg, 1] = elements[neg, 1].copy(), elements[neg, 0].copy()
    return elements


def _classify(
    nodes: np.ndarray,
    elements: np.ndarray,
    r_mid: float,
) -> np.ndarray:
    """Classify elements as cortex (True) or core (False) by centroid radius."""
    centroids = nodes[elements].mean(axis=1)          # (n_elems, 3)
    r = np.sqrt(centroids[:, 0]**2 + centroids[:, 1]**2)
    return r > r_mid


def _fixed_dofs(nodes: np.ndarray, r_inner: float) -> np.ndarray:
    """
    Return DOF indices to fix.

    - Inner boundary nodes (r ≤ r_inner * 1.05): fix x, y, z
    - All nodes: fix z  (plane-strain — no out-of-plane displacement)
    """
    n_nodes = len(nodes)
    r = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)

    # Inner boundary: all DOFs
    inner = np.where(r <= r_inner * 1.05)[0]
    inner_dofs = np.array([3*i + d for i in inner for d in range(3)])

    # Plane-strain: all z-DOFs
    z_dofs = np.arange(2, n_nodes * 3, 3)

    return np.unique(np.concatenate([inner_dofs, z_dofs]))
