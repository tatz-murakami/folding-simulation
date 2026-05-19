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


def precompute_ref_side(
    nodes: np.ndarray,
    pial_node_idx: np.ndarray,
    pial_faces: np.ndarray,
    chunk: int = 256,
) -> np.ndarray:
    """
    Sign of reference-frame signed distance for each (pial-node, pial-face)
    pair.  Used by the *sided* self-contact penalty to drive nodes back
    across a face after they have crossed to the wrong side.

    For each pial node p and pial face f in the *undeformed* mesh:
        d_signed_ref = (p_ref − v0_ref) · n̂_ref
    The sign (+1 / −1) of this scalar is the "right side" for that pair —
    the contact penalty force always points toward that side.

    Returns
    -------
    ref_side : (n_pial, n_face) int8 — values +1 or −1.
    """
    n_pial = len(pial_node_idx)
    n_face = pial_faces.shape[0]

    face_verts = nodes[pial_faces]                              # (n_face, 3, 3)
    v0   = face_verts[:, 0]
    e1   = face_verts[:, 1] - v0
    e2   = face_verts[:, 2] - v0
    nhat = np.cross(e1, e2)
    nlen = np.linalg.norm(nhat, axis=1, keepdims=True)
    nhat = nhat / np.maximum(nlen, 1e-14)

    pial_ref = nodes[pial_node_idx]                             # (n_pial, 3)

    ref_side = np.empty((n_pial, n_face), dtype=np.int8)
    # Chunk over pial nodes to keep the intermediate (chunk, n_face, 3)
    # tensor under memory limits — full broadcast would be n_pial*n_face*3
    # floats (~4 GB at production scale).
    for s in range(0, n_pial, chunk):
        e = min(s + chunk, n_pial)
        rel = pial_ref[s:e, None, :] - v0[None, :, :]           # (chunk, n_face, 3)
        d_signed = (rel * nhat[None, :, :]).sum(axis=2)         # (chunk, n_face)
        ref_side[s:e] = np.where(d_signed >= 0.0, 1, -1).astype(np.int8)
    return ref_side


def pial_contact_force_3d(
    pial_node_idx: np.ndarray,
    pial_faces: np.ndarray,
    allowed_pairs: np.ndarray,
    ref_side: np.ndarray | None,
    nodes: np.ndarray,
    u: np.ndarray,
    mesh_spacing: float,
    K_bulk: float,
    mode: str = 'sharp',
    sided='off',
) -> np.ndarray:
    """
    3D node-face self-contact penalty force.

    Four penalty forms are selectable via ``sided``:

    - ``'off'``  (== ``False``): Tallinen 2014 symmetric —
          ``penetration = max(0, h − |d_signed|)``
      force along ``sign(d_signed) · n̂``. No ``ref_side`` needed.
    - ``'strict'`` (== ``True``): sided extension — penetration =
      ``max(0, h − ref_side · d_signed)`` (unbounded on wrong side);
      direction ``ref_side · n̂``. Requires ``ref_side``.
    - ``'soft_ramp'``: sided direction, symmetric ramp magnitude —
      ``penetration = max(0, h − |d_signed|)``; direction
      ``ref_side · n̂``. Wrong-side nodes past ``|d|=h`` get zero
      force from this pair.
    - ``'soft_plateau'``: sided direction with ramp+plateau magnitude
      — on the correct side ``d_eff = ref_side·d_signed ∈ [0, h]``,
      ``penetration = h − d_eff``; on the wrong side
      (``d_eff < 0``), ``penetration = h`` (plateau at max).
      Wrong-side nodes at any depth get bounded restoring force.
    - ``'soft_gate'``: sided direction; ramp on correct side, ZERO on
      wrong side. Force is **discontinuous** at ``d_eff = 0``
      (jumps from max to 0 across the face plane). Opt-in for
      isolating "prevent only, never recover" physics.

    Bool aliases are accepted for back-compat: ``False`` → ``'off'``,
    ``True`` → ``'strict'``.

    Parameters
    ----------
    pial_node_idx : (n_pial,)  global pial node indices
    pial_faces    : (n_face,3) face triangles, global node indices
    allowed_pairs : (n_pial, n_face) bool — from precompute_ref_allowed_pairs
    ref_side      : (n_pial, n_face) int8 — from precompute_ref_side; +1 or −1.
                    Required for ``'strict'`` and ``'soft'``; ignored (and may
                    be ``None``) for ``'off'``.
    nodes         : (n_nodes, 3) reference coordinates
    u             : (3*n_nodes,) displacement vector
    mesh_spacing  : characteristic element size a (sets h = a/3)
    K_bulk        : bulk modulus K
    mode          : 'sharp' (default; Tallinen prefactor 4) or 'smooth'
                    (prefactor 1, gentler)
    sided         : 'off' (default) | 'strict' | 'soft' (str), or bool.

    Returns
    -------
    f_contact : (3*n_nodes,) force vector — sparse, nonzero only at pial DOFs
    """
    if isinstance(sided, bool):
        sided = 'strict' if sided else 'off'
    _SIDED_OPTS = ('off', 'strict', 'soft_ramp', 'soft_plateau', 'soft_gate')
    if sided not in _SIDED_OPTS:
        raise ValueError(
            f"sided must be one of {_SIDED_OPTS} (or bool); got {sided!r}")
    if sided != 'off' and ref_side is None:
        raise ValueError(f"pial_contact_force_3d(sided={sided!r}) requires ref_side")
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
        if sided == 'strict':
            # Sided unbounded: penetration = h - ref_side · d_signed.
            # Positive within h on correct side OR anywhere on the wrong
            # side (grows unboundedly with crossing depth).
            ref_s   = ref_side[cand, f].astype(np.float64)          # (k,) ±1
            penetration = h - ref_s * d_signed                      # (k,)
        elif sided == 'soft_ramp':
            # Sided direction, ramp magnitude: penetration = h − |d|
            # (same magnitude as 'off'); direction ref_side · n̂.
            ref_s   = ref_side[cand, f].astype(np.float64)          # (k,) ±1
            penetration = h - np.abs(d_signed)                      # (k,)
        elif sided == 'soft_plateau':
            # Sided direction; ramp on correct side, plateau at max on
            # wrong side. d_eff = ref·d; correct→penetration = h−d_eff,
            # wrong→penetration = h.
            ref_s   = ref_side[cand, f].astype(np.float64)          # (k,) ±1
            d_eff   = ref_s * d_signed                              # (k,)
            penetration = np.where(d_eff >= 0.0, h - d_eff, h)      # (k,)
        elif sided == 'soft_gate':
            # Sided direction; ramp on correct side, ZERO on wrong side.
            # Discontinuous magnitude at d_eff = 0 (opt-in trade-off).
            ref_s   = ref_side[cand, f].astype(np.float64)          # (k,) ±1
            d_eff   = ref_s * d_signed                              # (k,)
            penetration = np.where(d_eff >= 0.0, h - d_eff, 0.0)    # (k,)
        else:
            # Tallinen symmetric: penetration = h − |d_signed|;
            # direction sign(d_signed) (pushes away from the face plane).
            ref_s   = np.where(d_signed >= 0.0, 1.0, -1.0)          # (k,)
            penetration = h - np.abs(d_signed)                      # (k,)
        in_band = penetration > 0.0
        if not in_band.any():
            continue

        cand        = cand[in_band]
        p_pos       = p_pos[in_band]
        d_signed    = d_signed[in_band]
        ref_s       = ref_s[in_band]
        penetration = penetration[in_band]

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

        cand        = cand[inside]
        ref_s       = ref_s[inside]
        penetration = penetration[inside]
        b0 = w_bary[inside]                                         # weight for v0
        b1 = u_bary[inside]                                         # weight for v1
        b2 = v_bary[inside]                                         # weight for v2

        # Sided penalty:
        #   U = (c/h) · K · a² · penetration²
        #   f = -dU/d(d_signed) · ref_s · n̂  →  (2c/h) · K · a² · penetration · ref_s · n̂
        # sharp:  c = 4 → coeff 8/h
        # smooth: c = 1 → coeff 2/h
        if mode == 'sharp':
            f_mag = 8.0 * K_a2 * penetration / h
        else:  # 'smooth'
            f_mag = 2.0 * K_a2 * penetration / h

        # Direction: along ref_s · n̂_f — always toward the reference side.
        direction = ref_s[:, None] * n_hat[f][None, :]               # (k, 3)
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
