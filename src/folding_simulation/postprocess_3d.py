"""
3D post-processing helpers for the Phase 2 spherical-shell simulation.

Pure NumPy surface extraction — no napari import here. Visualisation is
done directly in the notebook so the rendering details stay visible to
the user.

Public API:
    pial_surface_triangles(nodes, tets, cortex_mask, R)        -> dict
    inner_clamp_triangles(nodes, tets, cortex_mask, R)         -> dict
    cortex_wm_interface_triangles(nodes, tets, R, T)           -> dict
    cortex_isosurface_triangles(nodes, tets, r_iso)            -> dict
    marching_tets_isosurface(nodes, tets, scalar)              -> dict

Each function returns a dict with:
    edges     : (V, 2) int — endpoint node indices per iso-vertex
    t         : (V,)  float — interp parameter in [0, 1] along the edge;
                  iso_vertex = (1 - t) * nodes[edges[:, 0]] +
                                    t  * nodes[edges[:, 1]]
    verts_ref : (V, 3) float — reference iso-vertex positions
    faces     : (F, 3) int — triangle connectivity into verts_ref

The notebook builds the deformed surface uniformly via:
    pos_a = nodes[edges[:, 0]] + u.reshape(-1, 3)[edges[:, 0]]
    pos_b = nodes[edges[:, 1]] + u.reshape(-1, 3)[edges[:, 1]]
    verts_def = (1 - t)[:, None] * pos_a + t[:, None] * pos_b

For pial / inner-clamp surfaces the vertices are mesh nodes themselves,
so we wrap them with degenerate edges = (idx, idx) and t = 0 (the lift
above collapses to nodes[idx] + u[idx]). For cortex/WM and arbitrary
intermediate iso-surfaces, marching_tets_isosurface generates new
vertices interpolated along tet edges so the surface sits exactly on
the requested iso-radius — no spiky face-extraction artefact.

Material-line tracking (radial fibers):
    sample_radial_seeds(directions, r_min, r_max, n_samples) -> (D, K, 3)
    locate_in_tets(points, nodes_ref, tets)                  -> (tet_idx, bary)
    deform_points(tet_idx, bary, tets, nodes)                -> (P, 3)

Together these visualise how a radial line in the reference shell
(X(s) = ŝ·r) curves under FEM deformation x = φ(X). Locate once against
the reference mesh; interpolate each snapshot with the cached
barycentric weights.
"""

import numpy as np
from scipy.spatial import cKDTree


def _boundary_faces_with_winding(tets: np.ndarray) -> np.ndarray:
    """
    Return all boundary triangles of a tet submesh, preserving original winding.

    A face is a boundary face when it appears in exactly one tet of the
    submesh. We pick the original (un-sorted) row from `raw` so the original
    node ordering — and thus the winding — survives.
    """
    if len(tets) == 0:
        return np.empty((0, 3), dtype=np.int64)
    face_pat = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    raw = tets[:, face_pat].reshape(-1, 3)
    sorted_faces = np.sort(raw, axis=1)
    uniq, inv, counts = np.unique(
        sorted_faces, axis=0, return_inverse=True, return_counts=True)
    boundary_uniq_mask = counts == 1
    first_occurrence = np.zeros(len(uniq), dtype=np.int64)
    first_occurrence[inv[::-1]] = np.arange(len(inv))[::-1]
    rep_idx = first_occurrence[boundary_uniq_mask]
    return raw[rep_idx]


def _orient_outward_and_compact(
    nodes: np.ndarray, faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-orient triangles so their normal points away from the origin,
    then compact node indices to a tight surface mesh."""
    if len(faces) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64)

    v = nodes[faces]
    n_face = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    centroid = v.mean(axis=1)
    flip = (n_face * centroid).sum(axis=1) < 0
    if flip.any():
        faces = faces.copy()
        faces[flip, 1], faces[flip, 2] = (
            faces[flip, 2].copy(), faces[flip, 1].copy())

    verts_idx = np.unique(faces)
    remap = np.full(nodes.shape[0], -1, dtype=np.int64)
    remap[verts_idx] = np.arange(len(verts_idx))
    return verts_idx, remap[faces].astype(np.int64)


def _submesh_surface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    submask: np.ndarray,
    r_min: float,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Boundary faces of tets[submask] whose centroid sits in [r_min, r_max]."""
    raw = _boundary_faces_with_winding(tets[submask])
    if len(raw) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64)
    r = np.linalg.norm(nodes[raw].mean(axis=1), axis=1)
    return _orient_outward_and_compact(nodes, raw[(r >= r_min) & (r <= r_max)])


def _node_vert_surface_dict(
    verts_idx: np.ndarray,
    faces: np.ndarray,
    nodes: np.ndarray,
) -> dict:
    """Wrap a node-vertex surface (pial / inner-clamp style) into the
    iso-surface dict format. ``edges = (i, i)`` and ``t = 0`` so the
    standard lift ``(1 − t)·a + t·b`` collapses back to
    ``nodes[i] + u[i]``."""
    verts_idx = np.asarray(verts_idx, dtype=np.int64)
    edges = np.column_stack([verts_idx, verts_idx])
    t = np.zeros(len(verts_idx), dtype=np.float64)
    verts_ref = nodes[verts_idx].copy()
    return {'edges': edges, 't': t, 'verts_ref': verts_ref, 'faces': faces}


# Local edges of a single tet (sorted endpoint local indices).
_TET_EDGE_PAIRS = np.array(
    [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64,
)

# 16-case marching-tets triangle table. Case bits 0..3 encode whether
# corner i has scalar < 0 (i.e. "inside"). Each entry lists triangles as
# triples of local edge indices (0..5); see _TET_EDGE_PAIRS for which
# local-corner pair each edge connects.
#
# Cases 0 and 15 (all out / all in) emit no triangles. The four
# one-corner-in cases and four one-corner-out cases each emit a single
# triangle from the 3 edges incident to the lone corner. The six
# two-in cases produce a quadrilateral split into two triangles. The
# winding is fixed up after the table lookup by reorienting each face
# so its normal points in the direction of increasing `scalar`.
_TET_TRI_TABLE = (
    (),                              # 0000
    ((0, 1, 2),),                    # 0001  corner 0 in
    ((0, 3, 4),),                    # 0010  corner 1 in
    ((1, 3, 4), (1, 4, 2)),          # 0011  corners 0, 1 in
    ((1, 3, 5),),                    # 0100  corner 2 in
    ((0, 3, 5), (0, 5, 2)),          # 0101  corners 0, 2 in
    ((0, 4, 5), (0, 5, 1)),          # 0110  corners 1, 2 in
    ((2, 4, 5),),                    # 0111  corners 0, 1, 2 in
    ((2, 4, 5),),                    # 1000  corner 3 in
    ((0, 4, 5), (0, 5, 1)),          # 1001  corners 0, 3 in
    ((0, 3, 5), (0, 5, 2)),          # 1010  corners 1, 3 in
    ((1, 3, 5),),                    # 1011  corners 0, 1, 3 in
    ((1, 3, 4), (1, 4, 2)),          # 1100  corners 2, 3 in
    ((0, 3, 4),),                    # 1101  corners 0, 2, 3 in
    ((0, 1, 2),),                    # 1110  corners 1, 2, 3 in
    (),                              # 1111
)


def marching_tets_isosurface(
    nodes: np.ndarray,
    tets: np.ndarray,
    scalar: np.ndarray,
) -> dict:
    """Marching-tetrahedra iso-surface where ``scalar`` changes sign.

    For each tet whose 4 corners have mixed signs of ``scalar``, linearly
    interpolate where each sign-changing edge crosses zero. The
    interpolated points sit exactly on the iso-surface to first order in
    mesh size and become the vertices of one or two triangles per cut
    tet (16-case lookup; see ``_TET_TRI_TABLE``). Iso-vertices shared by
    multiple tets across the same edge are de-duplicated.

    Parameters
    ----------
    nodes  : (N, 3) reference vertex positions.
    tets   : (M, 4) tet connectivity (indices into nodes).
    scalar : (N,) per-node scalar field; iso-surface is the zero set.

    Returns
    -------
    dict with keys ``edges`` (V, 2), ``t`` (V,), ``verts_ref`` (V, 3),
    ``faces`` (F, 3). See module docstring for the lift formula.
    Triangle winding is fixed up so the outward normal points in the
    direction of increasing ``scalar`` — for ``scalar = |x| - r_iso``
    that's radially outward.
    """
    nodes  = np.asarray(nodes,  dtype=np.float64)
    tets   = np.asarray(tets,   dtype=np.int64)
    scalar = np.asarray(scalar, dtype=np.float64)
    N = nodes.shape[0]

    in_mask = scalar[tets] < 0                            # (M, 4)
    case = (in_mask[:, 0].astype(np.uint8)
            | (in_mask[:, 1].astype(np.uint8) << 1)
            | (in_mask[:, 2].astype(np.uint8) << 2)
            | (in_mask[:, 3].astype(np.uint8) << 3))      # (M,)

    # Collect (tet_idx, e0_local, e1_local, e2_local) per emitted triangle.
    chunks = []
    for c in range(1, 15):
        tris = _TET_TRI_TABLE[c]
        if not tris:
            continue
        tet_mask = case == c
        if not tet_mask.any():
            continue
        tet_indices = np.where(tet_mask)[0]
        for tri in tris:
            chunk = np.empty((len(tet_indices), 4), dtype=np.int64)
            chunk[:, 0] = tet_indices
            chunk[:, 1] = tri[0]
            chunk[:, 2] = tri[1]
            chunk[:, 3] = tri[2]
            chunks.append(chunk)

    if not chunks:
        return {
            'edges': np.empty((0, 2), dtype=np.int64),
            't': np.empty(0, dtype=np.float64),
            'verts_ref': np.empty((0, 3), dtype=np.float64),
            'faces': np.empty((0, 3), dtype=np.int64),
        }

    face_records = np.concatenate(chunks, axis=0)          # (F, 4)
    F = face_records.shape[0]

    # Flatten to one entry per triangle-corner.
    flat_tet  = np.repeat(face_records[:, 0], 3)           # (3F,)
    flat_eloc = face_records[:, 1:].reshape(-1)            # (3F,)

    # Global endpoint nodes and interpolation parameter for each corner.
    a = tets[flat_tet, _TET_EDGE_PAIRS[flat_eloc, 0]]      # (3F,)
    b = tets[flat_tet, _TET_EDGE_PAIRS[flat_eloc, 1]]
    phi_a = scalar[a]
    phi_b = scalar[b]
    t_raw = phi_a / (phi_a - phi_b)

    # Canonicalise so (a, b) is always sorted, flipping t with it.
    flip = a > b
    sa = np.where(flip, b, a)
    sb = np.where(flip, a, b)
    st = np.where(flip, 1.0 - t_raw, t_raw)

    # De-duplicate unique edges across all triangle corners.
    keys = sa.astype(np.int64) * N + sb.astype(np.int64)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    V = len(unique_keys)
    ua = (unique_keys // N).astype(np.int64)
    ub = (unique_keys %  N).astype(np.int64)

    # All occurrences of the same edge agree on t (depends only on
    # phi at the two endpoints), so any winning write is correct.
    ut = np.zeros(V, dtype=np.float64)
    ut[inverse] = st

    edges = np.stack([ua, ub], axis=1)
    verts_ref = (1.0 - ut)[:, None] * nodes[ua] + ut[:, None] * nodes[ub]
    faces = inverse.reshape(F, 3).astype(np.int64)

    # Reorient triangles so normal points in the +scalar direction
    # (radially outward for scalar = |x| - r_iso).
    v = verts_ref[faces]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    centroid = v.mean(axis=1)
    flip_face = (normal * centroid).sum(axis=1) < 0
    if flip_face.any():
        faces = faces.copy()
        faces[flip_face, 1], faces[flip_face, 2] = (
            faces[flip_face, 2].copy(), faces[flip_face, 1].copy())

    return {
        'edges': edges,
        't': ut,
        'verts_ref': verts_ref,
        'faces': faces,
    }


def pial_surface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    cortex_mask: np.ndarray,
    R: float,
    pial_band: float | None = None,
) -> dict:
    """Outer (pial) skin of the cortex submesh: |centroid| > R − band.

    Vertices sit on Gmsh's outer sphere boundary, so we keep the
    face-extraction route and wrap it in the iso-surface dict format
    (with degenerate edges = (idx, idx), t = 0)."""
    band = 0.05 * R if pial_band is None else pial_band
    verts_idx, faces = _submesh_surface_triangles(
        nodes, tets, cortex_mask, R - band, np.inf)
    return _node_vert_surface_dict(verts_idx, faces, nodes)


def cortex_wm_interface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    R: float,
    T: float,
) -> dict:
    """Cortex / white-matter interface at reference radius R − T.

    Uses marching tetrahedra on ``scalar = |x| − (R − T)`` so the
    surface sits exactly at the requested radius, free of the spiky
    face-extraction artefact."""
    scalar = np.linalg.norm(nodes, axis=1) - (R - T)
    return marching_tets_isosurface(nodes, tets, scalar)


def inner_clamp_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    cortex_mask: np.ndarray,
    R: float,
    band: float | None = None,
) -> dict:
    """Inner clamped surface of the WM submesh at r = R / 2.

    Vertices sit on Gmsh's inner sphere boundary; same wrapping as
    pial_surface_triangles."""
    b = 0.05 * R if band is None else band
    verts_idx, faces = _submesh_surface_triangles(
        nodes, tets, ~cortex_mask, 0.0, R / 2.0 + b)
    return _node_vert_surface_dict(verts_idx, faces, nodes)


def plane_section_triangles(
    verts: np.ndarray,
    faces: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
) -> np.ndarray:
    """Intersection of a triangle mesh with a plane.

    Returns the line segments where the plane cuts through triangles.

    Parameters
    ----------
    verts        : (V, 3) vertex positions.
    faces        : (F, 3) triangle connectivity into `verts`.
    plane_point  : (3,) a point on the cutting plane.
    plane_normal : (3,) normal to the cutting plane (normalised internally).

    Returns
    -------
    segments : (N_seg, 2, 3) array where `segments[i, 0]` and
        `segments[i, 1]` are the two endpoints (in 3D) of the i-th
        intersection segment. Empty `(0, 2, 3)` if the plane doesn't
        cross any triangle.
    """
    n = plane_normal / np.linalg.norm(plane_normal)
    signed = (verts - plane_point) @ n                              # (V,)
    tri_signed = signed[faces]                                      # (F, 3)

    # Triangles whose vertices span both sides of the plane.
    crossing = (tri_signed > 0).any(axis=1) & (tri_signed < 0).any(axis=1)
    if not crossing.any():
        return np.empty((0, 2, 3), dtype=verts.dtype)

    cross_signs = tri_signed[crossing]                              # (F_c, 3)
    cross_verts = verts[faces[crossing]]                            # (F_c, 3, 3)
    F_c         = cross_signs.shape[0]

    # For each edge of each crossing triangle, compute the interpolated
    # crossing point and a mask of whether that edge crosses (signs differ).
    intersect = np.zeros((F_c, 3, 3), dtype=verts.dtype)
    crossed   = np.zeros((F_c, 3), dtype=bool)
    for ei, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)]):
        s_i = cross_signs[:, i]
        s_j = cross_signs[:, j]
        crossed[:, ei] = (s_i > 0) != (s_j > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = s_i / (s_i - s_j)
        v_i = cross_verts[:, i, :]
        v_j = cross_verts[:, j, :]
        intersect[:, ei, :] = v_i + t[:, None] * (v_j - v_i)

    # In general position each crossing triangle has exactly 2 crossed
    # edges. Degenerate cases (1 or 3 — caused by a vertex exactly on the
    # plane) are rare; skip them.
    good = crossed.sum(axis=1) == 2
    if not good.any():
        return np.empty((0, 2, 3), dtype=verts.dtype)

    intersect_good = intersect[good]                                # (F_g, 3, 3)
    crossed_good   = crossed[good]                                  # (F_g, 3)
    F_g            = crossed_good.shape[0]
    return intersect_good[crossed_good].reshape(F_g, 2, 3)


def cortex_isosurface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    r_iso: float,
) -> dict:
    """Iso-surface at reference radius ``r_iso`` via marching tetrahedra.

    Iso-vertices sit exactly at ``|x| = r_iso`` (linear interpolation
    along tet edges), so the surface is smooth regardless of where
    Gmsh placed interior nodes. For ``r_iso = R − T`` this matches
    ``cortex_wm_interface_triangles``; for arbitrary
    ``r_iso ∈ (R/2, R)`` it gives any intermediate cortex layer.
    """
    scalar = np.linalg.norm(nodes, axis=1) - r_iso
    return marching_tets_isosurface(nodes, tets, scalar)


def sample_radial_seeds(
    directions: np.ndarray,
    r_min: float,
    r_max: float,
    n_samples: int,
) -> np.ndarray:
    """Reference-frame coordinates of radial sample points.

    Parameters
    ----------
    directions : (D, 3) unit vectors. Each row is one ray from origin.
    r_min      : starting radius (just above the inner clamp R/2).
    r_max      : ending radius (just below the pial surface R).
    n_samples  : number of points sampled along each ray.

    Returns
    -------
    seeds : (D, n_samples, 3) reference coordinates X = ŝ · r.
    """
    r = np.linspace(r_min, r_max, n_samples)
    return directions[:, None, :] * r[None, :, None]


def _barycentric(
    points: np.ndarray, verts: np.ndarray,
) -> np.ndarray:
    """Vectorised barycentric coordinates.

    points : (..., 3) query points.
    verts  : (..., 4, 3) tet vertices, one tet per query (matching leading
             dims of `points`).

    Solves [v1−v0, v2−v0, v3−v0] · (λ1,λ2,λ3)ᵀ = p − v0, then sets
    λ0 = 1 − λ1 − λ2 − λ3.
    """
    v0 = verts[..., 0, :]
    basis = np.stack([
        verts[..., 1, :] - v0,
        verts[..., 2, :] - v0,
        verts[..., 3, :] - v0,
    ], axis=-1)
    rhs = (points - v0)[..., None]
    lams123 = np.linalg.solve(basis, rhs)[..., 0]
    lam0 = 1.0 - lams123.sum(axis=-1, keepdims=True)
    return np.concatenate([lam0, lams123], axis=-1)


def locate_in_tets(
    points: np.ndarray,
    nodes_ref: np.ndarray,
    tets: np.ndarray,
    k: int = 16,
    eps: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the containing tet and barycentric coordinates for each point.

    Builds a KD-tree on tet centroids, queries the k nearest tets per
    point, computes barycentric coordinates against each, and keeps the
    first one whose four coordinates all satisfy λ ≥ −eps. If no
    candidate matches at the current k, k is doubled and the search is
    retried for the unresolved points. Points that never fit any tet
    (typically because they lie just outside the mesh boundary) get
    clamped barycentric coordinates against their nearest tet — this
    keeps the output well-defined rather than silently dropping samples.

    Parameters
    ----------
    points    : (P, 3) reference-frame query coordinates.
    nodes_ref : (N, 3) reference-frame nodal coordinates.
    tets      : (M, 4) connectivity.
    k         : initial number of nearest centroids to test per point.
    eps       : tolerance on the λ ≥ 0 inclusion test.

    Returns
    -------
    tet_idx : (P,) int — index of the containing tet per point.
    bary    : (P, 4)   — barycentric coordinates in the row order of
                        `tets[tet_idx]`.
    """
    centroids = nodes_ref[tets].mean(axis=1)
    tree = cKDTree(centroids)

    P = len(points)
    M = len(tets)
    tet_idx = np.full(P, -1, dtype=np.int64)
    bary = np.zeros((P, 4))

    remaining = np.arange(P)
    current_k = min(k, M)

    while len(remaining) > 0:
        _, knn = tree.query(points[remaining], k=current_k)
        if knn.ndim == 1:
            knn = knn[:, None]

        verts = nodes_ref[tets[knn]]            # (R, k, 4, 3)
        pts = np.broadcast_to(
            points[remaining][:, None, :], verts.shape[:-2] + (3,))
        lam = _barycentric(pts, verts)          # (R, k, 4)

        valid = (lam >= -eps).all(axis=-1)
        any_valid = valid.any(axis=-1)
        first = valid.argmax(axis=-1)

        found = remaining[any_valid]
        chosen = first[any_valid]
        tet_idx[found] = knn[any_valid, chosen]
        bary[found] = lam[any_valid, chosen]

        remaining = remaining[~any_valid]
        if len(remaining) == 0 or current_k == M:
            break
        current_k = min(M, current_k * 2)

    if len(remaining) > 0:
        nn = tree.query(points[remaining], k=1)[1]
        verts = nodes_ref[tets[nn]]
        lam = _barycentric(points[remaining], verts)
        lam = np.clip(lam, 0.0, None)
        lam = lam / lam.sum(axis=-1, keepdims=True)
        tet_idx[remaining] = nn
        bary[remaining] = lam

    return tet_idx, bary


def deform_points(
    tet_idx: np.ndarray,
    bary: np.ndarray,
    tets: np.ndarray,
    nodes: np.ndarray,
) -> np.ndarray:
    """Interpolate cached material points onto a deformed configuration.

    Parameters
    ----------
    tet_idx : (P,)    containing-tet index, from `locate_in_tets`.
    bary    : (P, 4)  barycentric coordinates, from `locate_in_tets`.
    tets    : (M, 4)  connectivity (same as used in `locate_in_tets`).
    nodes   : (N, 3)  any nodal configuration (reference or deformed).

    Returns
    -------
    x : (P, 3) interpolated positions.
    """
    verts = nodes[tets[tet_idx]]
    return (bary[:, :, None] * verts).sum(axis=1)


def pial_mean_curvature(
    vertices: np.ndarray,
    faces: np.ndarray,
    query_points: np.ndarray | None = None,
    smoothing_radius: float = 0.05,
) -> np.ndarray:
    """Discrete mean curvature on a triangle mesh, smoothed over a ball.

    Wraps `trimesh.curvature.discrete_mean_curvature_measure`, which
    integrates the mean curvature over a small ball at each query point.
    Positive values indicate the surface curves *toward* the outward face
    normal (convex regions — e.g. gyral crests when the pial faces are
    outward-wound); negative values indicate concave regions (sulcal floors).

    Parameters
    ----------
    vertices         : (N, 3) mesh vertex positions.
    faces            : (M, 3) triangle connectivity, indices into `vertices`.
    query_points     : (Q, 3) points at which to evaluate curvature, or
                       None to query at every vertex position.
    smoothing_radius : radius of the integration ball around each query
                       point. Larger → smoother; smaller → more local.

    Returns
    -------
    curvature : (Q,) array if `query_points` is given, else (N,).
    """
    import trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if query_points is None:
        query_points = vertices
    return trimesh.curvature.discrete_mean_curvature_measure(
        mesh, query_points, radius=smoothing_radius,
    )


def compute_gi_3d(
    pial_vertices: np.ndarray,
    pial_faces: np.ndarray,
) -> dict:
    """Gyrification index for a deformed pial surface.

    GI = (sum of triangle areas of the pial mesh) /
         (surface area of the convex hull of the pial vertices)

    For an undeformed sphere GI ≈ 1 (modulo mesh-discretisation error).
    As folds form, pial area grows while the convex-hull area stays
    roughly constant, so GI > 1. Tallinen's Fig. 3 target: GI ≈ 2.8 at
    R/T = 20, g² = 5.

    Parameters
    ----------
    pial_vertices : (V, 3) deformed pial vertex positions.
    pial_faces    : (F, 3) triangle connectivity into `pial_vertices`.

    Returns
    -------
    dict with keys 'pial_area', 'hull_area', 'gi'.
    """
    from scipy.spatial import ConvexHull
    v   = pial_vertices[pial_faces]                                 # (F, 3, 3)
    e1  = v[:, 1] - v[:, 0]
    e2  = v[:, 2] - v[:, 0]
    pial_area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1).sum()
    hull_area = ConvexHull(pial_vertices).area
    return {
        'pial_area': float(pial_area),
        'hull_area': float(hull_area),
        'gi':        float(pial_area / hull_area),
    }


def gi_per_snapshot(
    pial_vertices_per_t: np.ndarray,
    pial_faces: np.ndarray,
) -> np.ndarray:
    """Gyrification index computed independently at every snapshot.

    Parameters
    ----------
    pial_vertices_per_t : (T, V, 3) deformed pial vertices, one slab
        per snapshot.
    pial_faces : (F, 3) triangle connectivity — assumed constant across
        snapshots (the reference topology).

    Returns
    -------
    gi : (T,) GI values, one per snapshot.
    """
    n_t = pial_vertices_per_t.shape[0]
    out = np.empty(n_t)
    for t in range(n_t):
        out[t] = compute_gi_3d(pial_vertices_per_t[t], pial_faces)['gi']
    return out
