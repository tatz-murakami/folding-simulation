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

    Parameters
    ----------
    nodes : (n_nodes, 3) reference coordinates
    u     : (n_nodes * 3,) flattened displacement

    Returns
    -------
    x : (n_nodes, 3) deformed coordinates
    """
    return nodes + u.reshape(-1, 3)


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
