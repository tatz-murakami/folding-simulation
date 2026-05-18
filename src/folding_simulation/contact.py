"""
Self-contact for cortical folding (Tallinen 2014).

Two regimes:

2D plane-strain rect domain (Phase 1)
-------------------------------------
Tallinen's 2D Materials and Methods:
    "Self-contact of the sulcus is accounted for by preventing the surface
     crossing the vertical line that defines the boundary."
    E_c = 4Ka²(h − d)² / h   when d < h = a/3
`contact_penalty_force` applies this as a per-iter force on pial x-DOFs.

3D spherical / ellipsoidal shell (Phase 2)
------------------------------------------
Tallinen's 3D Materials and Methods, p. 12671:
    "Self-contact of the surface is implemented by preventing nodes
     penetrating element faces at the surface. If a separation d between a
     node and face is less than the contact offset h (we use h = a mesh
     spacing in the initial configuration) it is considered a contact and
     penalized by an energy 4Ka²(h − d/2)². The contact force from this
     potential is interpolated to the vertex nodes of the face and an
     opposite force is given to the node in contact with the face."

`pial_contact_force_3d` implements this node-face penalty over the deformed
pial triangulation, with a scipy.cKDTree rebuilt each call for spatial
query. Two penalty forms are exposed:
    'sharp'  : energy 4Ka²(h − d/2)², force 4Ka²(h − d/2) along n̂_f
               (Tallinen literal — force jumps to zero at d=h)
    'smooth' : energy Ka²(h − d)²,    force 2Ka²(h − d)
               (interprets the paper as ((h−d)/2)²; force decays smoothly to 0 at d=h)

Reference-frame exclusion (precomputed once) skips contact for face/node
pairs whose initial node-face distance is below `r_excl` — this knocks
out face-self pairs, topological neighbours, and gyrus-local pairs in one
shot.
"""

import numpy as np
from scipy.spatial import cKDTree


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


# ---------------------------------------------------------------------------
# 3D node-face self-contact (Tallinen 2014, p. 12671)
# ---------------------------------------------------------------------------

def precompute_ref_allowed_pairs(
    nodes: np.ndarray,
    pial_node_idx: np.ndarray,
    pial_faces: np.ndarray,
    r_excl: float,
) -> np.ndarray:
    """
    Allowed (node, face) pair mask based on reference-frame distance.

    Pairs whose reference-frame node-to-face distance is < `r_excl` are
    excluded — this catches: (a) faces containing the node, (b) faces
    topologically adjacent to the node, (c) faces on the same gyrus crown.

    Parameters
    ----------
    nodes         : (n_nodes, 3) reference coordinates
    pial_node_idx : (n_pial,) global indices of pial nodes
    pial_faces    : (n_face, 3) face triangles as global node indices
    r_excl        : exclusion radius (distance threshold)

    Returns
    -------
    allowed : (n_pial, n_face) bool — True where contact is allowed
    """
    pial_pos    = nodes[pial_node_idx]                            # (n_pial, 3)
    face_verts  = nodes[pial_faces]                               # (n_face, 3, 3)
    face_centro = face_verts.mean(axis=1)                         # (n_face, 3)
    # Conservative: gate by centroid distance.  A node closer to the
    # centroid than r_excl is conservatively excluded — fine because
    # r_excl is meant to be a few × mesh spacing, much larger than face size.
    dist = np.linalg.norm(
        pial_pos[:, None, :] - face_centro[None, :, :], axis=2)   # (n_pial, n_face)
    allowed = dist >= r_excl

    # Always exclude the face's own three vertices, regardless of r_excl
    # (handles the degenerate r_excl = 0 case correctly).
    p2row = np.full(nodes.shape[0], -1, dtype=np.int64)
    p2row[pial_node_idx] = np.arange(len(pial_node_idx))
    for f in range(pial_faces.shape[0]):
        for v in pial_faces[f]:
            row = p2row[v]
            if row >= 0:
                allowed[row, f] = False
    return allowed


def pial_contact_force_3d(
    pial_node_idx: np.ndarray,
    pial_faces: np.ndarray,
    allowed_pairs: np.ndarray,
    nodes: np.ndarray,
    u: np.ndarray,
    mesh_spacing: float,
    K_bulk: float,
    mode: str = 'sharp',
) -> np.ndarray:
    """
    Tallinen 3D node-face self-contact penalty force.

    For each pial node p and pial triangle f passing the spatial filter
    (deformed distance < h = a) AND the allowed_pairs reference filter:
      • Find the foot point P of p on the face plane
      • If P lies inside the triangle (bary coords ≥ 0) and 0 < d < h, apply:
            'sharp'  : F_node = +4Ka²(h − d/2) · n̂_f   (jumps to 0 at d=h)
            'smooth' : F_node = +2Ka²(h − d)   · n̂_f   (decays smoothly to 0)
        The opposite force is distributed onto the three face vertices with
        barycentric weights.

    Parameters
    ----------
    pial_node_idx : (n_pial,)  global pial node indices
    pial_faces    : (n_face,3) face triangles, global node indices
    allowed_pairs : (n_pial, n_face) bool — from precompute_ref_allowed_pairs
    nodes         : (n_nodes, 3) reference coordinates
    u             : (3*n_nodes,) displacement vector
    mesh_spacing  : characteristic element size a (sets h = a)
    K_bulk        : bulk modulus K
    mode          : 'sharp' (default; Tallinen literal) or 'smooth'

    Returns
    -------
    f_contact : (3*n_nodes,) force vector — sparse, nonzero only at pial DOFs
    """
    if mode not in ('sharp', 'smooth'):
        raise ValueError(f"Unknown contact mode {mode!r}; expected 'sharp' or 'smooth'.")

    n_nodes = nodes.shape[0]
    f_contact = np.zeros(3 * n_nodes)

    h = mesh_spacing / 3.0    # Tallinen 3D: contact gap h = a/3
    K_a2 = K_bulk * mesh_spacing ** 2

    u_mat   = u.reshape(n_nodes, 3)
    pial_def = nodes[pial_node_idx] + u_mat[pial_node_idx]          # (n_pial, 3)

    face_def = nodes[pial_faces] + u_mat[pial_faces]                # (n_face, 3, 3)
    v0 = face_def[:, 0]
    v1 = face_def[:, 1]
    v2 = face_def[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    face_normal = np.cross(e1, e2)
    face_2area  = np.linalg.norm(face_normal, axis=1)               # = 2 * area
    safe = face_2area > 1e-14
    n_hat = np.zeros_like(face_normal)
    n_hat[safe] = face_normal[safe] / face_2area[safe, None]

    face_centro = face_def.mean(axis=1)                             # (n_face, 3)
    face_radius = np.linalg.norm(face_def - face_centro[:, None, :], axis=2).max(axis=1)

    # kd-tree over deformed pial nodes; query face-by-face.
    tree = cKDTree(pial_def)

    for f in range(pial_faces.shape[0]):
        if not safe[f]:
            continue
        cand = tree.query_ball_point(face_centro[f], r=h + face_radius[f])
        if not cand:
            continue
        cand = np.asarray(cand, dtype=np.int64)
        cand = cand[allowed_pairs[cand, f]]
        if cand.size == 0:
            continue

        p_pos = pial_def[cand]                                      # (k, 3)
        rel   = p_pos - v0[f]                                       # (k, 3)
        d_signed = rel @ n_hat[f]                                   # (k,)
        # Take both sides: a node penetrating from below has d<0 with
        # this orientation. We push along sign(d_signed) so the force
        # always drives the node away from the face plane.
        d_abs = np.abs(d_signed)
        in_band = d_abs < h
        if not in_band.any():
            continue

        cand    = cand[in_band]
        p_pos   = p_pos[in_band]
        d_signed = d_signed[in_band]
        d_abs    = d_abs[in_band]

        # Barycentric coords of the foot point P = p - d_signed * n_hat
        # Solve [e1 e2] [u, v]^T = (P - v0) in-plane.
        foot = p_pos - d_signed[:, None] * n_hat[f]
        rel_p = foot - v0[f]                                        # (k, 3)
        # Use 2D solve via least-squares on the face plane.
        d00 = e1[f] @ e1[f]
        d01 = e1[f] @ e2[f]
        d11 = e2[f] @ e2[f]
        denom = d00 * d11 - d01 * d01
        if denom < 1e-30:
            continue
        d0p = rel_p @ e1[f]
        d1p = rel_p @ e2[f]
        u_bary = (d11 * d0p - d01 * d1p) / denom
        v_bary = (d00 * d1p - d01 * d0p) / denom
        w_bary = 1.0 - u_bary - v_bary

        inside = (u_bary >= 0) & (v_bary >= 0) & (w_bary >= 0)
        if not inside.any():
            continue

        cand    = cand[inside]
        d_signed = d_signed[inside]
        d_abs    = d_abs[inside]
        b0 = w_bary[inside]                                         # weight for v0
        b1 = u_bary[inside]                                         # weight for v1
        b2 = v_bary[inside]                                         # weight for v2

        # Tallinen 2014 p. 12671:
        #   U = c·K·a²·(h−d)²/h  →  f = 2c·K·a²·(h−d)/h
        # sharp:  c = 4  (Tallinen literal)
        # smooth: c = 1  (quadratic, same energy scale, smooth at d = h)
        # The /h is what makes (h−d)/h dimensionless so f has force units.
        if mode == 'sharp':
            f_mag = 8.0 * K_a2 * (h - d_abs) / h
        else:  # 'smooth'
            f_mag = 2.0 * K_a2 * (h - d_abs) / h

        # Direction: push the node along sign(d_signed) * n̂_f
        direction = np.sign(d_signed)[:, None] * n_hat[f][None, :]   # (k, 3)
        F_node    = f_mag[:, None] * direction                       # (k, 3)

        # Scatter to global f_contact
        nd_global  = pial_node_idx[cand]                             # (k,)
        for kk in range(cand.size):
            nb = nd_global[kk]
            f_contact[3*nb + 0] += F_node[kk, 0]
            f_contact[3*nb + 1] += F_node[kk, 1]
            f_contact[3*nb + 2] += F_node[kk, 2]
            # Newton's third: opposite force, barycentric-distributed
            for face_v, w in zip(pial_faces[f], (b0[kk], b1[kk], b2[kk])):
                f_contact[3*face_v + 0] -= w * F_node[kk, 0]
                f_contact[3*face_v + 1] -= w * F_node[kk, 1]
                f_contact[3*face_v + 2] -= w * F_node[kk, 2]

    return f_contact
