"""
Post-processing: visualization and morphological metrics.

Functions
---------
deformed_nodes   : apply displacement to reference mesh
plot_2d          : matplotlib plot of deformed annular mesh
gyrification_index : ratio of total to exposed surface arc length (2D)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


def deformed_nodes(nodes: np.ndarray, u: np.ndarray) -> np.ndarray:
    """
    Return deformed nodal positions x = X + u.

    Works for both 2D CST (nodes (n,2), u (2n,)) and 3D tet (nodes (n,3), u (3n,)).

    Parameters
    ----------
    nodes : (n_nodes, 2) or (n_nodes, 3) reference coordinates
    u     : (n_nodes * dof_per_node,) flattened displacement

    Returns
    -------
    x : same shape as nodes
    """
    dof_per_node = nodes.shape[1]
    return nodes + u.reshape(-1, dof_per_node)


def plot_2d(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    cortex_mask: np.ndarray,
    title: str = "",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Plot the deformed 2D mesh (plane-strain annular geometry).

    Cortex elements are coloured differently from core elements.

    Parameters
    ----------
    nodes       : (n_nodes, 3) reference nodal coordinates
    elements    : (n_elems, 4) connectivity (tetrahedral, but only x-y used)
    u           : (n_dof,) displacement
    cortex_mask : (n_elems,) bool, True = cortex
    title       : optional plot title
    ax          : optional existing matplotlib axes

    Returns
    -------
    ax : matplotlib axes with the plot
    """
    x = deformed_nodes(nodes, u)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    # Extract unique triangular faces from the 2D elements
    # For a thin slab (one layer), elements have nodes in z=0 and z=t planes.
    # Plot the z=0 faces only (first 3 nodes of each tet form a triangle).
    for mask_val, color, label in [(True, '#e07b54', 'cortex'), (False, '#5b9bd5', 'core')]:
        elems = elements[cortex_mask == mask_val]
        if len(elems) == 0:
            continue
        for conn in elems:
            pts = x[conn[:3], :2]   # first 3 nodes, x-y only
            poly = plt.Polygon(pts, closed=True, fill=True, facecolor=color,
                               edgecolor='k', linewidth=0.2, alpha=0.7, label=label)
            ax.add_patch(poly)

    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.set_title(title)
    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    return ax


def plot_2d_fast(
    nodes: np.ndarray,
    elements: np.ndarray,
    u: np.ndarray,
    cortex_mask: np.ndarray,
    title: str = "",
    ax: plt.Axes | None = None,
    quads: np.ndarray | None = None,
    quad_cortex_mask: np.ndarray | None = None,
    quad_spacing: float | None = None,
) -> plt.Axes:
    """
    Fast deformed-mesh plot using PolyCollection (quads for CST, tripcolor for tet).

    Handles both mesh types automatically:
    - 2D CST with quads: pass quads=(n_quads,4) and quad_cortex_mask from
      rect_2d.quad_connectivity_cst() to render native quad cells.
    - 3D tet slab: extracts z=0 triangular faces, renders with tripcolor.

    quad_spacing : physical size of displayed grid cells (in mesh units). Computes
                   separate strides for x and y so cells appear square regardless of
                   mesh aspect ratio. If None, all quads are used for edges too.

    ~100–1000× faster than plot_2d for large meshes.
    """
    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch
    from matplotlib.collections import PolyCollection

    x = deformed_nodes(nodes, u)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    colors = np.array(['#5b9bd5', '#e07b54'])   # core=blue, cortex=orange

    if quads is not None:
        # ---- Native quad cells provided directly ----
        mask = quad_cortex_mask if quad_cortex_mask is not None else cortex_mask

        # All quads: filled colors, no edges
        verts_all = x[quads]
        face_colors = colors[mask.astype(int)]
        col_fill = PolyCollection(verts_all, facecolors=face_colors, edgecolors='none', alpha=0.85)
        ax.add_collection(col_fill)
        ax.update_datalim(verts_all.reshape(-1, 2))   # PolyCollection doesn't auto-update limits

        # Downsampled quads: edges only, no fill
        if quad_spacing is not None:
            # Infer grid dimensions from quad ordering (row-major: iy outer, ix inner)
            n_quads = len(quads)
            ref_x = nodes[quads[:, 0], 0]   # reference x of bottom-left node (undeformed)
            ref_y = nodes[quads[:, 0], 1]   # reference y of bottom-left node
            nx_inferred = len(np.unique(np.round(ref_x, 10)))
            ny_inferred = n_quads // nx_inferred
            dx = (ref_x.max() - ref_x.min()) / max(nx_inferred - 1, 1)
            dy = (ref_y.max() - ref_y.min()) / max(ny_inferred - 1, 1)
            sx = max(1, round(quad_spacing / dx))
            sy = max(1, round(quad_spacing / dy))
            idx = np.arange(n_quads).reshape(ny_inferred, nx_inferred)
            idx = idx[::sy, ::sx].ravel()
            verts_lines = x[quads[idx]]
        else:
            verts_lines = verts_all
        col_lines = PolyCollection(verts_lines, facecolors='none', edgecolors='k', linewidths=0.3)
        ax.add_collection(col_lines)

    elif nodes.shape[1] == 2 and elements.shape[1] == 3:
        # ---- Fallback: CST triangles shown as-is ----
        xy = x[:, :2]
        cmap = mcolors.ListedColormap(['#5b9bd5', '#e07b54'])
        triang = mtri.Triangulation(xy[:, 0], xy[:, 1], elements)
        ax.tripcolor(triang, facecolors=cortex_mask.astype(float), cmap=cmap,
                     vmin=0, vmax=1, edgecolors='none', alpha=0.85)

    else:
        # ---- 3D tet slab: extract z=0 triangular base faces ----
        cmap = mcolors.ListedColormap(['#5b9bd5', '#e07b54'])
        z_min = nodes[:, 2].min()
        is_z0 = np.abs(nodes[:, 2] - z_min) < 1e-10       # (n_nodes,) bool
        z0_global = np.where(is_z0)[0]
        global_to_z0 = np.full(len(nodes), -1, dtype=np.int32)
        global_to_z0[z0_global] = np.arange(len(z0_global), dtype=np.int32)

        z0_count    = is_z0[elements].sum(axis=1)
        base_tets   = elements[z0_count == 3]
        z0_mask_row = is_z0[base_tets]
        tris        = global_to_z0[base_tets[z0_mask_row].reshape(-1, 3)]
        c_field     = cortex_mask[z0_count == 3].astype(float)
        xy          = x[z0_global, :2]

        triang = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
        ax.tripcolor(triang, facecolors=c_field, cmap=cmap, vmin=0, vmax=1,
                     edgecolors='none', alpha=0.85)

    ax.legend(handles=[
        Patch(facecolor='#e07b54', label='cortex'),
        Patch(facecolor='#5b9bd5', label='core'),
    ], loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.set_title(title)
    return ax


def outer_surface_nodes_2d(nodes: np.ndarray, r_outer: float, tol: float = 0.01) -> np.ndarray:
    """
    Return indices of pial surface nodes from the z=0 layer only.

    Using only the z=0 layer avoids counting every node twice (the thin slab
    has nodes at z=0 and z=thickness with identical x-y positions).

    Parameters
    ----------
    nodes   : (n_nodes, 3) reference coordinates
    r_outer : outer radius of the annulus
    tol     : absolute tolerance for |r - r_outer| (should be < mesh spacing)

    Returns
    -------
    idx : (n_surface,) node indices
    """
    r = np.sqrt(nodes[:, 0]**2 + nodes[:, 1]**2)
    z_min = nodes[:, 2].min()
    on_pial = np.abs(r - r_outer) < tol
    on_z0   = np.abs(nodes[:, 2] - z_min) < 1e-10
    return np.where(on_pial & on_z0)[0]


def gyrification_index_2d(
    nodes: np.ndarray,
    u: np.ndarray,
    r_outer: float,
    tol: float = 0.01,
) -> float:
    """
    Gyrification Index (GI) for the 2D annular geometry.

    GI = total pial arc length / convex hull perimeter

    GI = 1 for a smooth circle, > 1 when the pial surface is folded.

    Parameters
    ----------
    nodes   : (n_nodes, 3) reference coordinates
    u       : (n_dof,) displacement
    r_outer : outer radius of annulus (reference)
    tol     : absolute tolerance for identifying pial nodes (should be < mesh spacing)

    Returns
    -------
    GI : float
    """
    from scipy.spatial import ConvexHull

    x = deformed_nodes(nodes, u)
    idx = outer_surface_nodes_2d(nodes, r_outer, tol)

    # Sort by REFERENCE angle so the polygon is traversed in order even when
    # the deformed surface is folded (deformed angles can be non-monotone).
    ref_angles = np.arctan2(nodes[idx, 1], nodes[idx, 0])
    order = np.argsort(ref_angles)
    idx_sorted = idx[order]

    pts = x[idx_sorted, :2]   # deformed x-y, in reference-angle order

    # Total pial arc length (closed polygon)
    diffs = np.diff(pts, axis=0, append=pts[:1])
    total_arc = np.sum(np.linalg.norm(diffs, axis=1))

    # Convex hull perimeter (ConvexHull.vertices are in CCW order)
    if len(pts) >= 3:
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]
        diffs_hull = np.diff(hull_pts, axis=0, append=hull_pts[:1])
        convex_arc = np.sum(np.linalg.norm(diffs_hull, axis=1))
    else:
        convex_arc = total_arc

    return total_arc / convex_arc if convex_arc > 0 else 1.0


def save_snapshots(snapshots: list[np.ndarray], path: str) -> None:
    """Save all displacement snapshots to a compressed numpy archive."""
    np.savez_compressed(path, *snapshots)
    print(f"Saved {len(snapshots)} snapshots to {path}")
