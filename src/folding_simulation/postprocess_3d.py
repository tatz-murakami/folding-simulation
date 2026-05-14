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
"""

import numpy as np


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
