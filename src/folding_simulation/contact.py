"""
Self-contact for cortical folding (Tallinen 2014).

Tallinen's model (Materials and Methods):
    "Self-contact of the sulcus is accounted for by preventing the surface
     crossing the vertical line that defines the boundary."
    Penalty energy: E_c = 4Ka²(h − d)² / h  when d < h = a/3
    where d is the separation between the pial node and the symmetry wall.

`contact_penalty_force` implements the Tallinen penalty as a force term added
to the residual each DR iteration. The force is nonzero within h = a/3 of the
wall and grows as the node approaches or crosses it.

`apply_lateral_contact_projection` (kept for reference) is the older hard-
projection scheme — not used by default.
"""

import numpy as np


def contact_penalty_force(
    pial_node_idx: np.ndarray,
    nodes: np.ndarray,
    u: np.ndarray,
    mesh_spacing: float,
    K_bulk: float,
    x_boundary: float = 0.0,
    right_wall: bool = False,
) -> np.ndarray:
    """
    Tallinen self-contact penalty force (Eq. in Materials and Methods).

    Penalty energy:  E_c = 4Ka²(h − d)² / h   for d < h = a/3
    Penalty force:   F   = 8Ka²(h − d) / h     pushing node away from wall

    Applied as a force contribution each DR iteration — not a post-update
    projection. The force is nonzero within h = a/3 of the wall so the
    boundary is approached smoothly rather than via hard clamping.

    Parameters
    ----------
    pial_node_idx : (n_pial,) global node indices of pial surface
    nodes         : (n_nodes, 2) reference coordinates
    u             : (n_dof,) displacement vector (read-only)
    mesh_spacing  : characteristic element size a
    K_bulk        : bulk modulus K
    x_boundary    : contact wall x-coordinate
    right_wall    : False → left wall (x_def >= x_boundary enforced);
                    True  → right wall (x_def <= x_boundary enforced)

    Returns
    -------
    f_contact : (n_dof,) force vector, nonzero only at pial x-DOFs
    """
    h = mesh_spacing / 3.0
    coeff = 8.0 * K_bulk * mesh_spacing ** 2 / h   # = 24 K a
    f_contact = np.zeros(len(u))
    for p in pial_node_idx:
        x_dof = 2 * p
        x_def = nodes[p, 0] + u[x_dof]
        if right_wall:
            d = x_boundary - x_def   # positive = away from right wall
        else:
            d = x_def - x_boundary   # positive = away from left wall
        if d < h:
            f_mag = coeff * (h - d)
            f_contact[x_dof] = -f_mag if right_wall else f_mag
    return f_contact


def apply_lateral_contact_projection(
    nodes: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    pial_node_idx: np.ndarray,
    dof_per_node: int = 2,
    x_boundary: float = 0.0,
    right_wall: bool = False,
) -> None:
    """
    Project pial nodes so they do not cross the sulcus symmetry wall.

    Modifies u and v **in place**. Called after each position update in the
    explicit DR loop.

    Parameters
    ----------
    nodes         : (n_nodes, 2) or (n_nodes, 3) reference positions
    u             : (n_dof,) displacement vector — modified in place
    v             : (n_dof,) velocity vector     — modified in place
    pial_node_idx : (n_pial,) global indices of pial surface nodes
    dof_per_node  : 2 for CST, 3 for tet-slab
    x_boundary    : contact wall x-coordinate
    right_wall    : if False (default), enforce x_def >= x_boundary (left wall);
                    if True, enforce x_def <= x_boundary (right wall = sulcus side)
    """
    for p in pial_node_idx:
        x_dof = dof_per_node * p      # x-DOF index of this pial node
        x_def = nodes[p, 0] + u[x_dof]
        violates = (x_def > x_boundary) if right_wall else (x_def < x_boundary)
        if violates:
            u[x_dof] = x_boundary - nodes[p, 0]   # push back to wall
            v[x_dof] = 0.0                         # kill x-velocity
