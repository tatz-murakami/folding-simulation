"""
Measure pial-pial and pial-vs-cortex/WM intersections in a Simulation
checkpoint.

Two distinct events that can look the same in a 3D render:

  1. **Pial-pial self-intersection** — two non-adjacent parts of the
     pial surface have come close and one passed through the other.
     This is what Tallinen's self-contact penalty is meant to prevent.
     Detection: for each pial vertex p, find any pial face f that is
       a) not in p's reference neighbourhood (`allowed_pairs[p, f]`),
       b) whose foot-of-perpendicular from p lies in-triangle in the
          deformed config,
       c) signed distance d(p, f) < 0 along the face's outward normal
          (i.e. p is on the "inside" of f).
     Any such (p, f) is a real self-intersection.

  2. **Pial vs cortex/WM material crossing** — a pial face has gone
     through the cortex/WM material interface. Tallinen's penalty does
     NOT cover this. Detection: for each pial node, project it onto
     its original radial column. If the deformed pial node is radially
     inside the deformed cortex/WM node on the same column, the column
     has "inverted" — a pathological mode where the cortex layer
     literally folded inside out.

Usage:
    ~/src/folding_simulation/.venv/bin/python scripts/diag_intersections.py \
        notebooks/checkpoint_phase2_g25000.npz
"""

from __future__ import annotations

import os
import sys
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from folding_simulation.solver import Simulation
from folding_simulation.contact import precompute_ref_allowed_pairs
from folding_simulation.postprocess_3d import (
    pial_surface_triangles, cortex_wm_interface_triangles,
)


def measure_pial_pial(
    pial_node_idx: np.ndarray,
    pial_faces: np.ndarray,        # global node indices
    allowed_pairs: np.ndarray,     # (n_pial, n_face) bool
    nodes_ref: np.ndarray,
    u: np.ndarray,                 # (3*n_nodes,) flat
) -> dict:
    """Count pial-pial self-intersections at one snapshot."""
    n_nodes = nodes_ref.shape[0]
    u_mat   = u.reshape(n_nodes, 3)
    pial_def = nodes_ref[pial_node_idx] + u_mat[pial_node_idx]      # (n_pial, 3)
    face_def = nodes_ref[pial_faces]     + u_mat[pial_faces]        # (n_face, 3, 3)

    v0 = face_def[:, 0]
    v1 = face_def[:, 1]
    v2 = face_def[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    fnorm = np.cross(e1, e2)
    area2 = np.linalg.norm(fnorm, axis=1)
    safe = area2 > 1e-14
    n_hat = np.zeros_like(fnorm)
    n_hat[safe] = fnorm[safe] / area2[safe, None]
    face_centro = face_def.mean(axis=1)

    # Use a generous candidate radius: any pial node within (1.5 × mesh-edge)
    # of a face centroid is a candidate. Mesh-edge in deformed config is
    # roughly the largest face-vertex span.
    face_radius = np.linalg.norm(face_def - face_centro[:, None, :], axis=2).max(axis=1)

    from scipy.spatial import cKDTree
    tree = cKDTree(pial_def)

    n_intersections = 0
    worst_d = 0.0
    worst_pair = (-1, -1)
    affected_nodes = set()

    for f in range(pial_faces.shape[0]):
        if not safe[f]:
            continue
        # Search radius = face_radius[f] + small buffer. Anything beyond
        # this can't have its foot inside the triangle.
        r_search = face_radius[f] + 1e-6
        cand = tree.query_ball_point(face_centro[f], r=r_search)
        if not cand:
            continue
        cand = np.asarray(cand, dtype=np.int64)
        cand = cand[allowed_pairs[cand, f]]
        if cand.size == 0:
            continue

        p_pos = pial_def[cand]
        rel = p_pos - v0[f]
        d_signed = rel @ n_hat[f]
        # Real penetration: signed distance < 0 (on the "inside" of face)
        inside_side = d_signed < 0.0
        if not inside_side.any():
            continue

        # Foot-in-triangle test
        foot = p_pos - d_signed[:, None] * n_hat[f]
        rel_p = foot - v0[f]
        d00 = e1[f] @ e1[f]
        d01 = e1[f] @ e2[f]
        d11 = e2[f] @ e2[f]
        denom = d00 * d11 - d01 * d01
        if denom < 1e-30:
            continue
        d0p = rel_p @ e1[f]
        d1p = rel_p @ e2[f]
        u_b = (d11 * d0p - d01 * d1p) / denom
        v_b = (d00 * d1p - d01 * d0p) / denom
        w_b = 1.0 - u_b - v_b
        in_tri = (u_b >= 0) & (v_b >= 0) & (w_b >= 0)
        hit = inside_side & in_tri
        if not hit.any():
            continue

        for k in np.where(hit)[0]:
            n_intersections += 1
            p_idx = cand[k]
            affected_nodes.add(int(p_idx))
            d = float(-d_signed[k])
            if d > worst_d:
                worst_d = d
                worst_pair = (int(p_idx), f)

    return {
        "n_pial_pial_intersections": n_intersections,
        "n_affected_pial_nodes":     len(affected_nodes),
        "worst_penetration_depth":   worst_d,
        "worst_pair_pial_face":      worst_pair,
    }


def measure_pial_inner(
    pial_node_idx: np.ndarray,
    cwm_verts_idx: np.ndarray,
    nodes_ref: np.ndarray,
    u: np.ndarray,
    R: float,
    T: float,
) -> dict:
    """
    For each pial node p, find the cortex/WM vertex q nearest to p in
    the REFERENCE frame along the same radial column. Then check whether
    in the deformed frame p still sits radially OUTSIDE q (with respect
    to the original radial direction at p_ref).

    A column is 'inverted' when (p_def − q_def) · n̂_ref(p) ≤ 0.
    """
    n_nodes = nodes_ref.shape[0]
    u_mat   = u.reshape(n_nodes, 3)
    pial_ref = nodes_ref[pial_node_idx]                # (n_pial, 3)
    cwm_ref  = nodes_ref[cwm_verts_idx]                # (n_cwm, 3)

    # Match each pial point to its nearest cortex/WM point in REFERENCE
    # by angular position (same radial column, since they sit on
    # concentric spheres in ref).
    n_hat_p = pial_ref / np.linalg.norm(pial_ref, axis=1, keepdims=True)
    n_hat_c = cwm_ref  / np.linalg.norm(cwm_ref,  axis=1, keepdims=True)

    # For each pial p, find cortex/WM q maximizing n_hat_p · n_hat_c
    # (i.e. same direction). For modest n_cwm this is O(n_pial × n_cwm)
    # but with both ~10k, that's 10^8 ops → ~3 GB intermediate; chunk it.
    n_pial = pial_ref.shape[0]
    n_cwm  = cwm_ref.shape[0]
    chunk = 256
    match_cwm = np.empty(n_pial, dtype=np.int64)
    for s in range(0, n_pial, chunk):
        e = min(s + chunk, n_pial)
        cos_table = n_hat_p[s:e] @ n_hat_c.T          # (chunk, n_cwm)
        match_cwm[s:e] = np.argmax(cos_table, axis=1)

    # Deformed positions
    pial_def = pial_ref + u_mat[pial_node_idx]
    cwm_def  = cwm_ref  + u_mat[cwm_verts_idx]

    fiber_def = pial_def - cwm_def[match_cwm]         # (n_pial, 3)
    signed_extent = (fiber_def * n_hat_p).sum(axis=1)  # along original radial

    n_inverted = int((signed_extent <= 0).sum())
    n_below_half_T = int((signed_extent < 0.5 * T).sum())
    return {
        "n_inverted_columns":   n_inverted,
        "n_compressed_<half_T": n_below_half_T,
        "min_signed_extent":    float(signed_extent.min()),
        "median_signed_extent": float(np.median(signed_extent)),
        "fiber_ref_length":     float(T),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="path to a Simulation .npz checkpoint")
    p.add_argument("--snapshot", type=int, default=-1,
                   help="snapshot index to analyse (-1 = last)")
    args = p.parse_args(argv)

    print(f"Loading {args.checkpoint}...")
    sim = Simulation.load(args.checkpoint)
    R = 1.0     # NOTE: assumes default geometry; Simulation doesn't store R
    T = 0.1     # NOTE: assumes T = 0.1
    print(f"  nodes={sim.nodes.shape[0]}, tets={sim.elements.shape[0]}")
    print(f"  snapshots cached: {len(sim.snapshots)}")
    print(f"  g_history: g_start={sim.g_history[0]:.3f} → "
          f"g_end={sim.g_history[-1]:.3f}")

    # Pial topology
    pial = pial_surface_triangles(sim.nodes, sim.elements, sim.cortex_mask, R=R)
    pial_node_idx = pial['edges'][:, 0].astype(np.int64)
    pial_faces    = pial_node_idx[pial['faces'].astype(np.int64)]
    n_pial = len(pial_node_idx)
    n_face = pial_faces.shape[0]
    print(f"  pial: {n_pial} nodes, {n_face} faces")

    # Cortex/WM topology
    cwm = cortex_wm_interface_triangles(sim.nodes, sim.elements, R=R, T=T)
    cwm_verts_idx = cwm['edges'][:, 0].astype(np.int64)
    print(f"  cortex/WM: {len(cwm_verts_idx)} vertices")

    # Allowed-pair mask for pial-pial (same r_excl convention as Sim)
    r_excl = getattr(sim, 'contact_r_excl', None) or (5.0 * sim.mesh_spacing)
    print(f"  r_excl = {r_excl:.4f}")
    allowed = precompute_ref_allowed_pairs(
        sim.nodes, pial_node_idx, pial_faces, r_excl)
    print(f"  allowed pairs: {int(allowed.sum())}/{allowed.size} "
          f"({100*allowed.mean():.1f}%)")

    snaps = sim.snapshots
    if len(snaps) == 0:
        print("No snapshots cached. Exiting.")
        return

    # Per-snapshot scan (last snapshot, or whichever the user picked)
    idx = args.snapshot if args.snapshot >= 0 else len(snaps) + args.snapshot
    idx = max(0, min(idx, len(snaps) - 1))
    u_flat = np.asarray(snaps[idx]).flatten()
    g_at = sim.g_history[idx] if idx < len(sim.g_history) else float('nan')

    print(f"\n=== Snapshot {idx} (g = {g_at:.4f}) ===")
    print("--- Pial-pial self-intersection ---")
    res_pp = measure_pial_pial(
        pial_node_idx, pial_faces, allowed, sim.nodes, u_flat)
    for k, v in res_pp.items():
        print(f"  {k:30s}: {v}")

    print("\n--- Pial vs cortex/WM (radial-column inversion) ---")
    res_ci = measure_pial_inner(
        pial_node_idx, cwm_verts_idx, sim.nodes, u_flat, R=R, T=T)
    for k, v in res_ci.items():
        print(f"  {k:30s}: {v}")


if __name__ == "__main__":
    main()
