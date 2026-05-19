"""
PNG-based protomap for the 3D sphere mesh.

A 2D PNG image (black filled disk on transparent background, with
optional white markings) is mapped onto one hemisphere of the sphere
and converted to a per-element growth-factor modulation. The other
hemisphere is left untouched (modulation = `g_black`, default 1.0).

Three projections are selectable for empirical comparison:

  * ``'orthographic'``: `(u, v) = (x, y)`. Simplest; preserves the
    disk's apparent silhouette but distorts area near the equator.
  * ``'lambert'``    : `(u, v) = (x, y) / sqrt(1 + z)`. Equal-area
    azimuthal — a brush stroke of given size in the PNG covers the
    same sphere area regardless of position. Recommended default.
  * ``'stereographic'`` : `(u, v) = (x, y) / (1 + z)`. Conformal
    (preserves angles), not area.

All three normalise so the equator (`z = 0`) maps to the unit circle
and the pole (`z = 1`) maps to the disk centre.

Image-axis convention: the PNG is read in the standard image-y-down
orientation (row 0 = top of image). The function flips y so that
"top of image" maps to "+v" in the sphere's local frame, which is
the natural way to paint and view the disk.
"""

from __future__ import annotations

import numpy as np


def _axis_to_R(hemisphere_axis: str) -> np.ndarray:
    """Rotation R such that R · axis = +z.

    Centroids are pre-multiplied by R (`c_rotated = R @ c.T`) so the
    chosen hemisphere axis aligns with +z before projection.
    """
    if hemisphere_axis == '+z':
        return np.eye(3)
    if hemisphere_axis == '-z':
        return np.diag([1.0, 1.0, -1.0])
    if hemisphere_axis == '+x':
        return np.array([[0, 0, -1],
                         [0, 1,  0],
                         [1, 0,  0]], dtype=np.float64)
    if hemisphere_axis == '-x':
        return np.array([[0, 0,  1],
                         [0, 1,  0],
                         [-1, 0, 0]], dtype=np.float64)
    if hemisphere_axis == '+y':
        return np.array([[1, 0,  0],
                         [0, 0, -1],
                         [0, 1,  0]], dtype=np.float64)
    if hemisphere_axis == '-y':
        return np.array([[1, 0, 0],
                         [0, 0, 1],
                         [0, -1, 0]], dtype=np.float64)
    raise ValueError(
        f"hemisphere_axis must be one of '+x','-x','+y','-y','+z','-z'; "
        f"got {hemisphere_axis!r}")


def _project_to_disk(d: np.ndarray, projection: str) -> tuple[np.ndarray, np.ndarray]:
    """Map unit-direction array ``d`` (shape (n, 3), already rotated so
    the chosen hemisphere axis is +z) to disk coords ``(u, v)``.

    Returns ``(u, v)`` arrays of shape (n,). Pole → (0, 0); equator →
    `u² + v² = 1`. On the wrong hemisphere (`z < 0`) returns NaN, which
    the caller treats as "no modulation".
    """
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    on_hemi = z >= 0.0

    u = np.full_like(x, np.nan)
    v = np.full_like(x, np.nan)

    if projection == 'orthographic':
        # (u, v) = (x, y); the unit disk is exactly the hemisphere
        # silhouette in this projection.
        u[on_hemi] = x[on_hemi]
        v[on_hemi] = y[on_hemi]
    elif projection == 'lambert':
        # (u, v) = (x, y) / sqrt(1 + z). Equator → unit circle.
        denom = np.sqrt(1.0 + z[on_hemi])
        u[on_hemi] = x[on_hemi] / denom
        v[on_hemi] = y[on_hemi] / denom
    elif projection == 'stereographic':
        # (u, v) = (x, y) / (1 + z). Equator → unit circle.
        denom = 1.0 + z[on_hemi]
        u[on_hemi] = x[on_hemi] / denom
        v[on_hemi] = y[on_hemi] / denom
    else:
        raise ValueError(
            f"projection must be 'orthographic'|'lambert'|'stereographic'; "
            f"got {projection!r}")

    return u, v


def _bilinear_sample(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 2-D scalar image at fractional pixel coords.

    ``img`` shape (H, W), ``px, py`` shape (n,). Pixels outside [0,W-1]
    × [0,H-1] return 0.
    """
    H, W = img.shape
    out = np.zeros_like(px, dtype=np.float64)
    inside = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
    if not inside.any():
        return out

    x0 = np.floor(px[inside]).astype(np.int64)
    y0 = np.floor(py[inside]).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    fx = px[inside] - x0
    fy = py[inside] - y0
    v00 = img[y0, x0]
    v10 = img[y0, x1]
    v01 = img[y1, x0]
    v11 = img[y1, x1]
    out[inside] = ((1 - fx) * (1 - fy) * v00 + fx * (1 - fy) * v10
                   + (1 - fx) * fy * v01 + fx * fy * v11)
    return out


def protomap_from_png(
    png_path: str,
    centroids: np.ndarray,
    R: float,
    projection: str = 'lambert',
    hemisphere_axis: str = '+z',
    rotation_deg: float = 0.0,
    g_black: float = 1.0,
    g_white: float = 2.5,
) -> np.ndarray:
    """
    Map a 2D PNG protomap onto one hemisphere of the sphere and return
    a per-element growth-factor modulation.

    The PNG is expected to be a black disk (or any image) on a
    transparent background; the disk is assumed inscribed in the
    image, centered, with radius ``min(H, W) / 2``. Pixel grayscale
    (mean of R, G, B), weighted by alpha, defines a whiteness field
    ``w ∈ [0, 1]``: black/transparent → 0, fully white → 1. Whiteness
    is then linearly mapped to a g modulation factor:

        ``g_factor = g_black + (g_white − g_black) · w``

    Parameters
    ----------
    png_path : str
        Path to the protomap PNG (RGBA expected; RGB is also accepted
        and the alpha channel is treated as 1 everywhere).
    centroids : (n_elem, 3) array
        Element centroid positions in the sphere frame.
    R : float
        Pial radius of the sphere mesh (used to normalise centroids
        to unit length).
    projection : 'orthographic' | 'lambert' (default) | 'stereographic'
        Disk → hemisphere mapping. See module docstring for the
        formulas and trade-offs.
    hemisphere_axis : '+x' | '-x' | '+y' | '-y' | '+z' (default) | '-z'
        Which axis points toward the disk centre (the "top" of the
        hemisphere). Centroids on the opposite hemisphere return
        ``g_black``.
    rotation_deg : float, default 0.0
        In-plane rotation (around the projection axis) of the
        painted pattern, in degrees. Positive = counter-clockwise
        when viewed from the chosen ``+axis`` looking toward the
        origin. 180 flips the disk; 90 rotates it a quarter-turn.
    g_black : float, default 1.0
        Modulation for fully-black or transparent pixels — the
        baseline "no modulation".
    g_white : float, default 2.5
        Modulation for fully-white pixels. A reasonable choice is
        ``1 + ALPHA`` so a white pixel matches the current peak growth.

    Returns
    -------
    g_factor : (n_elem,) array of floats in ``[min(g_black, g_white),
        max(g_black, g_white)]``. ``g_black`` for centroids on the
        opposite hemisphere or sampled at off-disk / transparent
        pixels.
    """
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError(
            "protomap_from_png needs Pillow. Install with `uv add pillow`."
        ) from e

    img_raw = np.array(Image.open(png_path).convert('RGBA'))
    H, W, _ = img_raw.shape
    rgb = img_raw[..., :3].astype(np.float64) / 255.0
    alpha = img_raw[..., 3].astype(np.float64) / 255.0
    gray = rgb.mean(axis=2)
    # Whiteness weighted by alpha; transparent → 0.
    whiteness = gray * alpha

    # Rotate centroids so the chosen axis aligns with +z, then
    # normalise to unit sphere.
    R_rot = _axis_to_R(hemisphere_axis)
    c = centroids @ R_rot.T
    norms = np.linalg.norm(c, axis=1)
    safe = norms > 1e-12
    d = np.zeros_like(c)
    d[safe] = c[safe] / norms[safe, None]

    # Project to disk (u, v) ∈ unit disk; nan on wrong hemisphere.
    u, v = _project_to_disk(d, projection)

    # In-plane rotation: positive `rotation_deg` rotates the painted
    # pattern CCW (viewed from +axis). Implemented by sampling at the
    # un-rotated point — i.e. rotate (u, v) by −rotation_deg.
    if rotation_deg != 0.0:
        theta = np.radians(rotation_deg)
        ct, st = np.cos(theta), np.sin(theta)
        u_new =  u * ct + v * st
        v_new = -u * st + v * ct
        u, v = u_new, v_new

    # Image pixel coordinates of the inscribed disk:
    #   centre = (W/2, H/2), radius = min(H, W)/2.
    # u maps to image x rightward; v maps to image y *upward*, so flip y.
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0
    R_img = min(H, W) / 2.0
    px = cx + u * R_img
    py = cy - v * R_img            # image y is downward; flip so +v → up

    # Off-disk (NaN) → 0 whiteness → g_black.
    has_uv = np.isfinite(u)
    w = np.zeros(len(centroids), dtype=np.float64)
    if has_uv.any():
        w[has_uv] = _bilinear_sample(whiteness, px[has_uv], py[has_uv])
        # Also force whiteness to 0 outside the unit disk (safety;
        # bilinear sampler already returns 0 outside the image, but
        # the inscribed disk is smaller than the image rectangle).
        outside = (u[has_uv] ** 2 + v[has_uv] ** 2) > 1.0
        w[np.where(has_uv)[0][outside]] = 0.0

    return g_black + (g_white - g_black) * w
