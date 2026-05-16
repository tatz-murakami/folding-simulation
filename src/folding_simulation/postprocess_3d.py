"""
3D post-processing helpers for the Phase 2 spherical-shell simulation.

Pure NumPy surface extraction — no napari import here. Visualisation is
done directly in the notebook so the rendering details stay visible to
the user.

Public API:
    pial_surface_triangles(nodes, tets, cortex_mask, R) -> (verts_idx, faces)
    cortex_wm_interface_triangles(nodes, tets, cortex_mask, R, T)
        -> (verts_idx, faces)
    inner_clamp_triangles(nodes, tets, cortex_mask, R)
        -> (verts_idx, faces)

Each function returns:
    verts_idx : (P,) int — global node indices used by the surface
    faces     : (F, 3) int — triangles, indices into `verts_idx`

The notebook builds the deformed surface with
    verts_def = nodes[verts_idx] + u.reshape(-1, 3)[verts_idx]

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


def pial_surface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    cortex_mask: np.ndarray,
    R: float,
    pial_band: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Outer (pial) skin of the cortex submesh: |centroid| > R − band."""
    band = 0.05 * R if pial_band is None else pial_band
    return _submesh_surface_triangles(
        nodes, tets, cortex_mask, R - band, np.inf)


def cortex_wm_interface_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    cortex_mask: np.ndarray,
    R: float,
    T: float,
    band: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inner boundary of the cortex submesh ≈ cortex / white-matter interface
    at radius R − T."""
    b = 0.5 * T if band is None else band
    return _submesh_surface_triangles(
        nodes, tets, cortex_mask, R - T - b, R - T + b)


def inner_clamp_triangles(
    nodes: np.ndarray,
    tets: np.ndarray,
    cortex_mask: np.ndarray,
    R: float,
    band: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inner clamped surface of the WM submesh at r = R / 2."""
    b = 0.05 * R if band is None else band
    return _submesh_surface_triangles(
        nodes, tets, ~cortex_mask, 0.0, R / 2.0 + b)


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
    cortex_mask: np.ndarray,
    r_iso: float,
    band: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Iso-surface at *reference* radius `r_iso` inside the cortex band.

    Builds the boundary between cortex tets above r_iso and those below,
    giving an interior layer of the cortex at the prescribed reference
    radius. For r_iso = R it degenerates to the pial surface; for
    r_iso = R − T it degenerates to the cortex/WM interface.

    The returned vertex coordinates are still reference positions —
    apply `sim.u` to see the deformed shape, exactly like the other
    surface helpers.

    Parameters
    ----------
    nodes, tets, cortex_mask : same as the other helpers.
    r_iso : reference radius at which to extract the iso-surface; must
        lie within (R − T, R).
    band : ±radial tolerance for filtering boundary faces. Default 5% of
        r_iso, which works for any reasonable mesh density.
    """
    b = 0.05 * r_iso if band is None else band
    centroids = nodes[tets].mean(axis=1)
    r_c       = np.linalg.norm(centroids, axis=1)
    # Cortex tets whose centroids sit outside r_iso. The boundary of this
    # submesh has two surfaces: the outer pial (r ≈ R) and the inner
    # iso-surface (r ≈ r_iso). The radial filter below selects the latter.
    submask = cortex_mask & (r_c > r_iso)
    return _submesh_surface_triangles(nodes, tets, submask, r_iso - b, r_iso + b)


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
