"""
Batch driver: run the `sphere_irregular_g` simulation once per PNG template.

Each worker is a separate subprocess that builds its own mesh and CUDA
context, runs the simulation to ``--g-max``, and saves a checkpoint to
``<output>/<template_stem>/checkpoint.npz``. Workers run in parallel via
``concurrent.futures.ProcessPoolExecutor`` with the spawn start method
(required for safe CUDA in children).

Usage
-----
    uv run scripts/run_protomap_batch.py \\
        --templates 'references/template_*.png' \\
        --output    output/protomap_batch \\
        --workers   2 \\
        --g-max     2.0 \\
        --skip-existing

Defaults mirror ``notebooks/sphere_irregular_g.ipynb``. Override on the
CLI; everything else is fixed by the same constants the notebook uses.
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# ---------------------------------------------------------------------------
# Worker — must be at module top so `spawn` can import it cleanly.
# ---------------------------------------------------------------------------

def _run_one(args_tuple):
    """Run a single simulation for one PNG template.

    Returns ``(template_path, success, message, wall_seconds)``.
    Any exception in the body is caught and returned as a failure so a
    bad template doesn't take down the whole batch.
    """
    template_path, out_dir, params = args_tuple
    template = Path(template_path)
    out_path = Path(out_dir) / template.stem / 'checkpoint.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    try:
        # Lazy imports inside the worker — spawn re-imports per process,
        # which (re)initialises CUDA per worker as required.
        proj_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(proj_root / 'src'))
        sys.path.insert(0, str(proj_root))

        import numpy as np
        from mesh import sphere_3d
        from folding_simulation.material import lame_from_bulk
        from folding_simulation.solver import Simulation
        from folding_simulation.postprocess_3d import pial_surface_triangles

        # ---- Mesh -----------------------------------------------------------
        nodes, tets, cortex_mask, fixed_dofs, elem_normals, *_ = sphere_3d.generate(
            R=params['R'], T=params['T'],
            mesh_size=params['MESH_SIZE'],
            mesh_size_factor_inner=params['MESH_FACTOR'],
            seed=params['SEED'],
        )
        n_elems = len(tets)

        # ---- Growth field (sigmoid × density × protomap) -------------------
        centroids = nodes[tets].mean(axis=1)
        r_cent    = np.linalg.norm(centroids, axis=1)
        y_depth   = params['R'] - r_cent

        if params['BINARY_GROWTH']:
            sigmoid_shape = (y_depth < params['T']).astype(float)
        else:
            sigmoid_shape = 1.0 / (1.0 + np.exp(
                params['SIGMOID_SHARPNESS'] * (y_depth / params['T'] - 1.0)))
        density_factor = (params['R'] / np.clip(r_cent, 1e-12, None)) ** 2
        g_shape = sigmoid_shape * density_factor
        g_shape = g_shape / g_shape.max()
        # Relative fibre density ρ, kept separate from the sigmoid for the
        # volumetric growth law; sigmoid_shape * rho_shape == g_shape.
        rho_shape = density_factor / (sigmoid_shape * density_factor).max()

        # Protomap modulation
        from folding_simulation.protomap import protomap_from_png
        proto_g = protomap_from_png(
            str(template_path), centroids, R=params['R'],
            projection=params['PROTOMAP_PROJ'],
            hemisphere_axis=params['PROTOMAP_AXIS'],
            rotation_deg=params['PROTOMAP_ROTATION_DEG'],
            g_black=params['PROTOMAP_G_BLACK'],
            g_white=params['PROTOMAP_G_WHITE'],
        )
        g_shape = g_shape * (proto_g / params['PROTOMAP_G_BLACK'])
        _c_proto = g_shape.max()
        g_shape = g_shape / _c_proto
        rho_shape = rho_shape * (proto_g / params['PROTOMAP_G_BLACK']) / _c_proto

        # ---- Material fields ------------------------------------------------
        _, lam = lame_from_bulk(params['MU'], params['K_3D'])
        mu_field  = np.full(n_elems, params['MU'])
        lam_field = np.full(n_elems, lam)

        # ---- Pial topology for self-contact --------------------------------
        if params['CONTACT_MODE'] is not None:
            _pial         = pial_surface_triangles(
                nodes, tets, cortex_mask, R=params['R'])
            _verts_idx    = _pial['edges'][:, 0]
            pial_node_idx = _verts_idx
            pial_faces    = _verts_idx[_pial['faces']]
        else:
            pial_node_idx = None
            pial_faces    = None

        # ---- Build Simulation ----------------------------------------------
        sim = Simulation(
            nodes, tets, cortex_mask,
            mu_field, lam_field, fixed_dofs,
            mesh_spacing=params['MESH_SIZE'],
            K_bulk=params['K_3D'],
            elem_normals=elem_normals,
            # Volumetric growth law: depth sigmoid σ and fibre density ρ
            # are passed separately (added volume ∝ ρ).
            g_field_shape=sigmoid_shape,
            g_density_shape=rho_shape,
            g_perturb=params['G_PERTURB'],
            g_perturb_seed=params['SEED'],
            plane_strain_growth=False,
            pial_node_idx=pial_node_idx,
            pial_faces=pial_faces,
            contact_mode=(params['CONTACT_MODE']
                          if params['CONTACT_MODE'] is not None else 'sharp'),
            contact_r_excl=params['CONTACT_R_EXCL'],
            contact_sided=params['CONTACT_SIDED'],
            material_model=params['MATERIAL_MODEL'],
            volumetric_smoothing=params['VOLUMETRIC_SMOOTHING'],
        )

        # ---- Run ------------------------------------------------------------
        sim.run(
            g_max=params['G_MAX'],
            dg=params['DG'],
            solver=params['SOLVER'],
            fire=params['FIRE'],
            fire_dt_factor=params['FIRE_DT_FAC'],
            device=params['DEVICE'],
            dr_max_iter=params['DR_MAX_ITER'],
            dr_tol=params['DR_TOL'],
            dr_abs_accept_tol=params['DR_ABS_ACCEPT_TOL'],
            dt_factor=params['DT_FACTOR'],
            dg_min=params['DG'] / 4.0,
        )

        sim.save(str(out_path))
        wall = time.perf_counter() - t0
        msg = (f'g_final={sim.g_current:.4f} snapshots={len(sim.snapshots)} '
               f'max_u={float(np.abs(sim.u).max()):.4f}')
        return template_path, True, msg, wall

    except Exception as e:
        wall = time.perf_counter() - t0
        return template_path, False, f'{type(e).__name__}: {e}\n{traceback.format_exc()}', wall


# ---------------------------------------------------------------------------
# Multi-GPU worker — one persistent subprocess pinned to one GPU.
# ---------------------------------------------------------------------------

def _gpu_worker_loop(gpu_id, work_items):
    """Process every (template_path, out_dir, params) on one fixed GPU.

    CUDA_VISIBLE_DEVICES is set BEFORE any CUDA-aware import (CuPy /
    Numba CUDA) so the worker's CUDA context binds to the chosen
    physical GPU. Each ``_run_one`` call then does its own lazy
    imports of cupy/numba inside this same process — they re-use the
    pinned context.

    Each completed template prints a line so progress is visible
    across processes; results are written to disk by ``_run_one``
    itself (no return-channel needed).
    """
    import os as _os
    _os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    from pathlib import Path as _Path
    for item in work_items:
        tpl, ok, msg, wall = _run_one(item)
        tag = 'OK' if ok else 'FAIL'
        # Single line per result, prefixed by physical GPU id.
        print(f'[gpu{gpu_id}] {tag} ({wall:6.1f}s)  {_Path(tpl).name}  '
              f'— {msg.splitlines()[0]}', flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_params(args) -> dict:
    """Bundle the simulation parameters into a picklable dict (no closures)."""
    return {
        # Geometry
        'R':              args.R,
        'T':              args.T,
        'MESH_SIZE':      args.mesh_size,
        'MESH_FACTOR':    args.mesh_factor,
        # Material
        'MU':             args.mu,
        'K_3D':           5.0 * args.mu,
        'MATERIAL_MODEL': args.material_model,
        'VOLUMETRIC_SMOOTHING': args.volumetric_smoothing,
        # Growth
        'G_MAX':          args.g_max,
        'DG':             args.dg,
        'G_PERTURB':      0.0,
        'SEED':           args.seed,
        'SIGMOID_SHARPNESS': 10.0,
        'BINARY_GROWTH':  False,
        # Contact
        'CONTACT_MODE':   args.contact_mode,
        'CONTACT_R_EXCL': 2.0 * args.T,
        'CONTACT_SIDED':  args.contact_sided,
        # Protomap
        'PROTOMAP_PROJ':       args.proj,
        'PROTOMAP_AXIS':       args.axis,
        'PROTOMAP_ROTATION_DEG': args.rotation_deg,
        'PROTOMAP_G_BLACK':    args.g_black,
        'PROTOMAP_G_WHITE':    args.g_white,
        # Solver
        'SOLVER':         'explicit',
        'FIRE':           True,
        'FIRE_DT_FAC':    1.0,
        'DEVICE':         'gpu',
        'DR_MAX_ITER':    args.dr_max_iter,
        'DR_TOL':         args.dr_tol,
        'DR_ABS_ACCEPT_TOL': args.dr_abs_accept_tol,
        'DT_FACTOR':      0.05,
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--templates', default='references/template_*.png',
                   help='glob for input PNGs (default: references/template_*.png)')
    p.add_argument('--output', default='output/protomap_batch',
                   help='root output directory (default: output/protomap_batch)')
    p.add_argument('--workers', type=int, default=2,
                   help='parallel processes (default: 2; 1 = sequential). '
                        'Ignored when --gpus is set (workers = number of GPUs).')
    p.add_argument('--gpus', default='',
                   help='comma-separated GPU ids to spread workers across, e.g. '
                        "'0,1,2,4'. One worker process per id (so duplicates "
                        "are allowed: '0,0,1,1' = 2 workers each on GPU 0 and "
                        '1). Each worker pinned via CUDA_VISIBLE_DEVICES; '
                        'templates are round-robin partitioned across workers. '
                        'Empty (default) = single-GPU mode using --workers.')
    p.add_argument('--workers-per-gpu', type=int, default=1,
                   help='convenience multiplier — replicate each id in --gpus '
                        'this many times. e.g. --gpus 0,1,2,4 --workers-per-gpu 2 '
                        'is the same as --gpus 0,0,1,1,2,2,4,4. Use to share each '
                        'GPU between multiple processes via CUDA time-slicing '
                        '(memory adds up; check your GPU has the budget).')
    p.add_argument('--skip-existing', action='store_true',
                   help='skip a template if its checkpoint.npz already exists')

    # Simulation parameters — defaults mirror sphere_irregular_g.ipynb
    p.add_argument('--g-max',    type=float, default=2.0, help='peak growth (= 1 + ALPHA)')
    p.add_argument('--dg',       type=float, default=0.0025)
    p.add_argument('--R',        type=float, default=1.0)
    p.add_argument('--T',        type=float, default=0.10)
    p.add_argument('--mesh-size',   type=float, default=0.04)
    p.add_argument('--mesh-factor', type=float, default=2.0)
    p.add_argument('--mu',       type=float, default=1.0)
    p.add_argument('--seed',     type=int,   default=0)
    p.add_argument('--material-model', default='tallinen',
                   choices=['tallinen', 'tallinen_invertible'])
    p.add_argument('--volumetric-smoothing', default='none',
                   choices=['none', 'bonet_burton'])
    p.add_argument('--contact-mode',  default='sharp',
                   choices=['sharp', 'smooth', 'none'])
    p.add_argument('--contact-sided', default='soft_ramp',
                   choices=['off', 'strict', 'soft_ramp', 'soft_plateau', 'soft_gate'])

    # Protomap params (default values matching the notebook)
    p.add_argument('--proj', default='lambert',
                   choices=['orthographic', 'lambert', 'stereographic'])
    p.add_argument('--axis', default='+x',
                   choices=['+x', '-x', '+y', '-y', '+z', '-z'])
    p.add_argument('--rotation-deg', type=float, default=180.0)
    p.add_argument('--g-black', type=float, default=1.0)
    p.add_argument('--g-white', type=float, default=0.0)

    # DR knobs
    p.add_argument('--dr-max-iter',      type=int,   default=5000)
    p.add_argument('--dr-tol',           type=float, default=1e-4)
    p.add_argument('--dr-abs-accept-tol', type=float, default=1.0)

    args = p.parse_args()

    # Resolve template paths (CWD-relative glob).
    templates = sorted(glob.glob(args.templates))
    if not templates:
        print(f'No templates matched glob: {args.templates!r}', file=sys.stderr)
        sys.exit(2)

    # Optionally skip work that's already on disk.
    out_root = Path(args.output)
    if args.skip_existing:
        kept = []
        for t in templates:
            ck = out_root / Path(t).stem / 'checkpoint.npz'
            if ck.exists():
                print(f'  skip (exists): {ck}')
            else:
                kept.append(t)
        templates = kept

    if not templates:
        print('Nothing to do. Exiting.')
        return

    params = _build_params(args)

    # Multi-GPU branch: one persistent worker per GPU, round-robin
    # partition of templates. Pinning uses CUDA_VISIBLE_DEVICES, set
    # inside each worker before any CUDA import.
    if args.gpus.strip():
        gpu_ids = [int(s) for s in args.gpus.split(',') if s.strip()]
        # Replicate each id N times for --workers-per-gpu N. After this,
        # one entry == one worker process; multiple entries with the same
        # value means that GPU runs that many concurrent processes.
        if args.workers_per_gpu > 1:
            gpu_ids = [g for g in gpu_ids for _ in range(args.workers_per_gpu)]
        n_workers = len(gpu_ids)
        unique_gpus = sorted(set(gpu_ids))
        # Round-robin: worker i gets templates[i::n_workers].
        chunks = [
            [(t, str(out_root), params) for t in templates[i::n_workers]]
            for i in range(n_workers)
        ]
        per_gpu = {g: gpu_ids.count(g) for g in unique_gpus}
        print(f'Batch: {len(templates)} template(s) across {n_workers} workers '
              f'on GPUs {unique_gpus} ({per_gpu} workers per GPU; '
              f'{[len(c) for c in chunks]} templates per worker).')
        print(f'Output root: {out_root}')
        print(f'g_max={args.g_max}, dg={args.dg}, mesh_size={args.mesh_size}')
        print()

        ctx = mp.get_context('spawn')
        procs = []
        for gpu_id, chunk in zip(gpu_ids, chunks):
            if not chunk:
                continue
            p = ctx.Process(target=_gpu_worker_loop, args=(gpu_id, chunk))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
        # Non-zero exit if any worker died abnormally.
        bad = [p for p in procs if p.exitcode != 0]
        if bad:
            print(f'\n{len(bad)} worker(s) exited non-zero.', file=sys.stderr)
            sys.exit(1)
        print('\nAll GPUs done.')
        return

    print(f'Batch: {len(templates)} template(s), {args.workers} worker(s).')
    print(f'Output root: {out_root}')
    print(f'g_max={args.g_max}, dg={args.dg}, mesh_size={args.mesh_size}')
    print()

    work = [(t, str(out_root), params) for t in templates]
    n_done = n_ok = 0
    failed = []

    # spawn is required for CUDA-aware multiprocessing — fork-inherited
    # CUDA contexts are unsafe.
    ctx = mp.get_context('spawn')

    if args.workers <= 1:
        # Sequential path — simpler tracebacks, no process pool overhead.
        for w in work:
            tpl, ok, msg, wall = _run_one(w)
            n_done += 1; n_ok += int(ok)
            tag = 'OK' if ok else 'FAIL'
            print(f'[{n_done}/{len(work)}] {tag} ({wall:5.1f}s)  {Path(tpl).name}')
            print(f'    {msg.splitlines()[0]}')
            if not ok:
                failed.append((tpl, msg))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futures = {ex.submit(_run_one, w): w[0] for w in work}
            for fut in as_completed(futures):
                tpl, ok, msg, wall = fut.result()
                n_done += 1; n_ok += int(ok)
                tag = 'OK' if ok else 'FAIL'
                print(f'[{n_done}/{len(work)}] {tag} ({wall:5.1f}s)  {Path(tpl).name}')
                print(f'    {msg.splitlines()[0]}')
                if not ok:
                    failed.append((tpl, msg))

    print()
    print(f'Done: {n_ok}/{len(work)} successful.')
    if failed:
        print('Failures:')
        for tpl, msg in failed:
            print(f'  {Path(tpl).name}: {msg.splitlines()[0]}')
        sys.exit(1)


if __name__ == '__main__':
    main()
