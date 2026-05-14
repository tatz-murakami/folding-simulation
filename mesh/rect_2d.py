"""
Generate a 2D rectangular bilayer mesh matching Tallinen 2014 Fig. 2.

Geometry (Tallinen Materials and Methods)
-----------------------------------------
- Rectangular domain: width = T (one gyrus half), depth = 10*T
- Top row: gray matter (cortex), depth = T
- Below: white matter (core), depth = 9*T
- Top surface: free
- Bottom surface: clamped (all DOFs fixed)
- Lateral sides: symmetric BCs (x-DOF fixed, y/z free)
- Plane-strain: z-DOFs fixed everywhere

Surface normal for growth tensor: [0, 1, 0] everywhere (upward = toward pial).
Growth is purely tangential to the top surface = horizontal (x-direction).

The domain spans x ∈ [0, width], y ∈ [0, depth] with y=depth at the top (pial).
y=0 is the bottom (clamped inner boundary).

Sigmoid growth profile:
    y_from_pial = depth - y   (distance down from pial surface)
    g(y) = 1 + alpha / (1 + exp(10*(y_from_pial/T - 1)))

Pial surface normal: [0, 1, 0] (pointing upward) for all elements.
"""

import numpy as np


def generate_cst(
    T: float = 1.0,
    depth_factor: float = 10.0,
    nx: int = 149,
    ny: int = 599,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a native 2D CST (constant-strain triangle) mesh matching Tallinen 2014.

    This is the Tallinen-faithful version: native 2D nodes (no z-extrusion),
    2 DOFs per node (u_x, u_y). The default grid 150×600 (nx=149, ny=599)
    matches the paper exactly.

    Parameters
    ----------
    T            : cortical thickness
    depth_factor : total depth as multiple of T (Tallinen: 10)
    nx           : elements in x direction  (nodes = nx+1; Tallinen: 149 → 150 nodes)
    ny           : elements in y direction  (nodes = ny+1; Tallinen: 599 → 600 nodes)

    Returns
    -------
    nodes           : (n_nodes, 2)   2D reference coordinates
    elements        : (n_elems, 3)   triangle connectivity
    cortex_mask     : (n_elems,) bool
    fixed_dofs      : (n_fixed,)     DOF indices (2 DOFs per node)
    pial_xy         : (nx+1, 2)
    pial_normals_xy : (nx+1, 2)
    T_field         : (nx+1,)
    """
    width = T
    depth = depth_factor * T

    xs = np.linspace(0.0, width, nx + 1)
    ys = np.linspace(0.0, depth, ny + 1)
    xg, yg = np.meshgrid(xs, ys)
    nodes = np.column_stack([xg.ravel(), yg.ravel()])   # (n_nodes, 2)

    def node_idx(iy, ix):
        return iy * (nx + 1) + ix

    # Alternating-diagonal triangulation (checkerboard pattern): rectangles
    # where (ix+iy) is even use diagonal a–c; odd use diagonal b–d.
    # This makes the mesh reflection-symmetric under x↔−x for centered
    # rectangular domains, so a point-force symmetry breaker can actually
    # drive the fold direction (a uniform-diagonal mesh swamps small
    # perturbations with its own structural anisotropy).
    triangles = []
    for iy in range(ny):
        for ix in range(nx):
            a = node_idx(iy,   ix)
            b = node_idx(iy,   ix + 1)
            c = node_idx(iy+1, ix + 1)
            d = node_idx(iy+1, ix)
            if (ix + iy) % 2 == 0:
                triangles.append([a, b, c])
                triangles.append([a, c, d])
            else:
                triangles.append([a, b, d])
                triangles.append([b, c, d])

    elements = np.array(triangles, dtype=int)
    elements = _fix_orientations_2d(nodes, elements)

    # Cortex: top 60 rows of elements (y centroid > depth - T)
    centroids_y = nodes[elements].mean(axis=1)[:, 1]
    cortex_mask = centroids_y > (depth - T)

    fixed_dofs = _fixed_dofs_cst(nodes, nx, ny, depth)

    pial_xy         = np.column_stack([xs, np.full_like(xs, depth)])
    pial_normals_xy = np.tile([0.0, 1.0], (len(xs), 1))
    T_field         = np.full(len(xs), T)

    return nodes, elements, cortex_mask, fixed_dofs, pial_xy, pial_normals_xy, T_field


def quad_connectivity_cst(
    nodes: np.ndarray,
    nx: int,
    ny: int,
    T: float,
    depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the native quad connectivity for a CST mesh (one quad per grid cell).

    Parameters
    ----------
    nodes : (n_nodes, 2) node coordinates from generate_cst
    nx    : number of elements in x (same as passed to generate_cst)
    ny    : number of elements in y
    T     : cortical thickness
    depth : total domain depth (= depth_factor * T)

    Returns
    -------
    quads           : (nx*ny, 4) int — node indices [a, b, c, d] CCW
    quad_cortex_mask: (nx*ny,) bool
    """
    quads = np.empty((nx * ny, 4), dtype=int)
    k = 0
    for iy in range(ny):
        for ix in range(nx):
            a = iy       * (nx + 1) + ix
            b = iy       * (nx + 1) + ix + 1
            c = (iy + 1) * (nx + 1) + ix + 1
            d = (iy + 1) * (nx + 1) + ix
            quads[k] = [a, b, c, d]
            k += 1
    centroids_y = nodes[quads].mean(axis=1)[:, 1]
    quad_cortex_mask = centroids_y > (depth - T)
    return quads, quad_cortex_mask


def pial_node_indices_cst(
    nodes_2d: np.ndarray,
    depth: float,
    tol: float | None = None,
) -> np.ndarray:
    """
    Return pial surface node indices for a 2D CST mesh, sorted by x.

    Parameters
    ----------
    nodes_2d : (n_nodes, 2)
    depth    : y-coordinate of pial surface
    tol      : y-tolerance

    Returns
    -------
    idx : (n_pial,) int
    """
    if tol is None:
        tol = depth / 1000.0
    mask = np.abs(nodes_2d[:, 1] - depth) < tol
    idx  = np.where(mask)[0]
    return idx[np.argsort(nodes_2d[idx, 0])]


def corner_pial_dof_cst(
    nodes_2d: np.ndarray,
    depth: float,
    side: str = 'left',
    direction: int = 1,
) -> int:
    """
    Return the 2D DOF index of a corner pial node for sulcus initiation.

    Parameters
    ----------
    nodes_2d  : (n_nodes, 2)
    depth     : pial y-coordinate
    side      : 'left' or 'right'
    direction : 0=x, 1=y  (Tallinen: downward = y, so direction=1)

    Returns
    -------
    dof : int  (= 2*node + direction)
    """
    pial = pial_node_indices_cst(nodes_2d, depth)
    node = pial[0] if side == 'left' else pial[-1]
    return 2 * node + direction


def extract_line_cst(
    nodes: np.ndarray,
    u: np.ndarray,
    nx: int,
    ny: int,
    T: float,
    depth_factor: float = 10.0,
    *,
    column: int | None = None,
    row: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract a vertical or horizontal line of nodes from a CST rect mesh,
    returning reference coords, deformed coords, and a gray-matter mask.

    Exactly one of `column` or `row` must be given.

    Parameters
    ----------
    nodes        : (n_nodes, 2) reference coordinates from generate_cst
    u            : (n_dof,) or (n_nodes, 2) displacement field — typically a
                   single entry from sim.snapshots or sim.u
    nx, ny       : element counts used when building the mesh
    T            : cortical thickness
    depth_factor : total depth as multiple of T (Tallinen: 10)
    column       : ix ∈ [0, nx] — the i-th vertical line, bottom → top
    row          : iy ∈ [0, ny] — the i-th horizontal line, left → right

    Returns
    -------
    orig_xy  : (n_line, 2) reference coordinates of the line
    final_xy : (n_line, 2) deformed coordinates (= orig_xy + u[idx])
    is_gray  : (n_line,) bool — True where node sits in the cortex
               (y_ref > depth_factor*T - T). Strict `>` matches the rule
               used for `cortex_mask` in generate_cst.
    """
    if (column is None) == (row is None):
        raise ValueError("Exactly one of `column` or `row` must be given.")

    nx_nodes = nx + 1
    ny_nodes = ny + 1

    if column is not None:
        if not 0 <= column <= nx:
            raise ValueError(f"column must be in [0, {nx}], got {column}")
        idx = np.arange(ny_nodes) * nx_nodes + column
    else:
        if not 0 <= row <= ny:
            raise ValueError(f"row must be in [0, {ny}], got {row}")
        idx = row * nx_nodes + np.arange(nx_nodes)

    u2 = np.asarray(u).reshape(-1, 2)
    orig_xy  = nodes[idx]
    final_xy = orig_xy + u2[idx]

    depth   = depth_factor * T
    is_gray = orig_xy[:, 1] > (depth - T)

    return orig_xy, final_xy, is_gray


def generate(
    T: float = 1.0,
    depth_factor: float = 10.0,
    nx: int = 30,
    ny: int = 300,
    thickness: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a 2D rectangular bilayer mesh extruded to a thin 3D slab.

    Parameters
    ----------
    T            : cortical thickness (gray matter layer depth)
    depth_factor : total depth as multiple of T (Tallinen uses 10)
    nx           : number of elements in x (width) direction
    ny           : number of elements in y (depth) direction
    thickness    : z-extrusion depth (plane-strain slab)

    Returns
    -------
    nodes           : (n_nodes, 3)
    elements        : (n_elems, 4)   linear tetrahedra
    cortex_mask     : (n_elems,) bool
    fixed_dofs      : (n_fixed,)  DOF indices with u=0
    pial_xy         : (nx+1, 2)   pial surface sample points (y = total_depth)
    pial_normals_xy : (nx+1, 2)   outward normals at pial surface = [0, 1]
    T_field         : (nx+1,)     cortical thickness at each pial point = T (uniform)
    """
    width = T
    depth = depth_factor * T

    # 2D node grid: x ∈ [0, width], y ∈ [0, depth]  (y=depth is pial surface)
    xs = np.linspace(0.0, width, nx + 1)
    ys = np.linspace(0.0, depth, ny + 1)
    xg, yg = np.meshgrid(xs, ys)             # shape (ny+1, nx+1)
    nodes_2d = np.column_stack([xg.ravel(), yg.ravel()])

    def node_idx(iy, ix):
        return iy * (nx + 1) + ix

    # Triangulate each rectangle into 2 triangles (crossed pattern)
    triangles = []
    for iy in range(ny):
        for ix in range(nx):
            a = node_idx(iy,   ix)
            b = node_idx(iy,   ix+1)
            c = node_idx(iy+1, ix+1)
            d = node_idx(iy+1, ix)
            triangles.append([a, b, c])
            triangles.append([a, c, d])

    triangles = np.array(triangles, dtype=int)

    # Extrude to 3D slab
    nodes, elements = _extrude(nodes_2d, triangles, thickness)

    # Cortex: elements with centroid y > depth - T
    centroids_y = nodes[elements].mean(axis=1)[:, 1]
    cortex_mask = centroids_y > (depth - T)

    fixed_dofs = _fixed_dofs(nodes, nx, ny, depth)

    # Pial surface data (for sigmoid growth and normals)
    pial_y = depth
    pial_xy = np.column_stack([xs, np.full_like(xs, pial_y)])
    pial_normals_xy = np.tile([0.0, 1.0], (len(xs), 1))   # upward
    T_field = np.full(len(xs), T)

    return nodes, elements, cortex_mask, fixed_dofs, pial_xy, pial_normals_xy, T_field


# ---------------------------------------------------------------------------
# CST internal helpers
# ---------------------------------------------------------------------------

def _fix_orientations_2d(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Ensure CCW orientation (positive det J) for 2D triangles."""
    X = nodes[elements]                               # (n_elems, 3, 2)
    e1 = X[:, 1] - X[:, 0]
    e2 = X[:, 2] - X[:, 0]
    cross_z = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    neg = cross_z < 0
    if neg.any():
        elements[neg, 1], elements[neg, 2] = elements[neg, 2].copy(), elements[neg, 1].copy()
    return elements


def _fixed_dofs_cst(
    nodes: np.ndarray,
    nx: int,
    ny: int,
    depth: float,
) -> np.ndarray:
    """
    Tallinen boundary conditions for 2D CST mesh (2 DOFs per node):
    - Bottom (y=0)  : all DOFs clamped
    - Lateral sides : x-DOF fixed (symmetric BC)
    - Top (y=depth) : FREE
    """
    tol   = depth / ny / 2.0
    x_min = nodes[:, 0].min()
    x_max = nodes[:, 0].max()
    x_tol = (x_max - x_min) / nx / 2.0

    bottom  = np.where(np.abs(nodes[:, 1]) < tol)[0]
    lateral = np.where(
        (np.abs(nodes[:, 0] - x_min) < x_tol) |
        (np.abs(nodes[:, 0] - x_max) < x_tol)
    )[0]

    bottom_dofs  = np.array([2*i + d for i in bottom  for d in range(2)], dtype=int)
    lateral_dofs = (2 * lateral).astype(int)   # x-DOF = 2*i + 0

    return np.unique(np.concatenate([bottom_dofs, lateral_dofs]))


# ---------------------------------------------------------------------------
# Helper functions (explicit solver setup)
# ---------------------------------------------------------------------------

def pial_node_indices(
    nodes: np.ndarray,
    depth: float,
    tol: float | None = None,
) -> np.ndarray:
    """
    Return global indices of pial surface nodes (z=0 layer), sorted by x.

    Used to set up self-contact in the explicit solver.

    Parameters
    ----------
    nodes : (n_nodes, 3)
    depth : total domain depth (y-coordinate of pial surface)
    tol   : y-tolerance; defaults to depth/1000

    Returns
    -------
    idx : (n_pial,) int  — node indices sorted by x-coordinate
    """
    if tol is None:
        tol = depth / 1000.0
    # z=0 layer: nodes in first half of the doubled node list
    n_2d = len(nodes) // 2
    mask = (np.abs(nodes[:n_2d, 1] - depth) < tol)
    idx_2d = np.where(mask)[0]
    # Sort by x-coordinate
    order = np.argsort(nodes[idx_2d, 0])
    return idx_2d[order]


def corner_pial_dof(
    nodes: np.ndarray,
    depth: float,
    side: str = 'left',
    direction: int = 1,
) -> int:
    """
    Return the DOF index of a pial corner node for sulcus initiation.

    Parameters
    ----------
    nodes     : (n_nodes, 3)
    depth     : total domain depth (y-coordinate of pial surface)
    side      : 'left' (x=0) or 'right' (x=width)
    direction : 0=x, 1=y (Tallinen applies downward = y-direction force)

    Returns
    -------
    dof : int
    """
    pial_idx = pial_node_indices(nodes, depth)
    if side == 'left':
        node = pial_idx[0]
    else:
        node = pial_idx[-1]
    return 3 * node + direction


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extrude(
    nodes_2d: np.ndarray,
    triangles: np.ndarray,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude 2D triangular mesh to a thin 3D slab (same pattern as annulus_2d)."""
    n = len(nodes_2d)
    nodes = np.vstack([
        np.hstack([nodes_2d, np.zeros((n, 1))]),
        np.hstack([nodes_2d, np.full((n, 1), thickness)]),
    ])
    elements = []
    for a, b, c in triangles:
        d, e, f = a + n, b + n, c + n
        elements += [[a, b, c, e], [a, c, e, f], [a, e, f, d]]
    elements = np.array(elements, dtype=int)
    elements = _fix_orientations(nodes, elements)
    return nodes, elements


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
    nx: int,
    ny: int,
    depth: float,
) -> np.ndarray:
    """
    Fix DOFs matching Tallinen boundary conditions:
    - Bottom (y=0): all DOFs clamped (inner boundary)
    - Lateral sides (x=0 and x=width): x-DOF fixed (symmetric BC)
    - All nodes: z-DOF fixed (plane-strain)

    Note: top (y=depth, pial surface) is FREE.
    """
    n_nodes_2d = (nx + 1) * (ny + 1)
    n_nodes = len(nodes)
    tol = depth / ny / 2.0    # half an element height

    # Bottom nodes (y ≈ 0) — both z=0 and z=thickness layers
    bottom = np.where(np.abs(nodes[:, 1]) < tol)[0]
    bottom_dofs = np.array([3*i + d for i in bottom for d in range(3)], dtype=int)

    # Lateral nodes (x ≈ 0 or x ≈ width) — fix x-DOF only
    x_min = nodes[:, 0].min()
    x_max = nodes[:, 0].max()
    x_tol = (x_max - x_min) / nx / 2.0
    lateral = np.where(
        (np.abs(nodes[:, 0] - x_min) < x_tol) |
        (np.abs(nodes[:, 0] - x_max) < x_tol)
    )[0]
    lateral_dofs = (3 * lateral).astype(int)    # x-DOF = 3*i + 0

    # All nodes: z-DOF fixed (plane-strain)
    z_dofs = np.arange(2, n_nodes * 3, 3, dtype=int)

    return np.unique(np.concatenate([bottom_dofs, lateral_dofs, z_dofs]))
