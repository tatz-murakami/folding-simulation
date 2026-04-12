"""
Self-contact for cortical folding (Tallinen 2014).

Tallinen's model (Materials and Methods):
    "Self-contact of the sulcus is accounted for by preventing the surface
     crossing the vertical line that defines the boundary."

For the 2D rectangular domain the symmetry boundary is at x=0. As the sulcus
deepens, pial nodes can fold past x=0 into negative x. We enforce the
constraint x_deformed >= 0 by projecting violating nodes back to x=0 and
zeroing their x-velocity (inelastic collision with the boundary wall).

This is applied as a post-update projection in the explicit DR loop — it is
NOT a force term. No penalty constant is needed.
"""

import numpy as np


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
