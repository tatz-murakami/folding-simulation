"""
Phase 1 simulation: 2D annular bilayer buckling.

Reproduces the core physics of Tallinen et al. (2014) in a simplified 2D
annular geometry. The cortex (outer ring) grows tangentially while the core
(inner disk) does not. When the growth factor g exceeds a critical threshold,
the bilayer buckles and folds spontaneously.

Usage
-----
    uv run scripts/run_phase1.py [--g-max 1.5] [--steps 50] [--output output/]

Expected result
---------------
Spontaneous buckling of the cortical layer into a folded pattern.
The number of folds is approximately:
    N ≈ pi / arcsin(lambda / (2 * r_mid))
where lambda ≈ 2*pi*t * (mu_cortex / (3*mu_core))^(1/3) is the buckling wavelength.

Parameters (Tallinen 2014 normalised)
--------------------------------------
    mu_cortex / mu_core ≈ 30   (stiffness ratio)
    nu ≈ 0.45                  (nearly incompressible)
    t / r_mid ≈ 0.1            (cortex thickness / brain radius)
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from folding_simulation.material import lame_parameters
from folding_simulation.solver import run
from folding_simulation.postprocess import plot_2d, gyrification_index_2d, save_snapshots

# Add mesh directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mesh'))
import annulus_2d


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Geometry
R_INNER  = 0.6    # inner radius of core
R_MID    = 0.9    # cortex-core interface
R_OUTER  = 1.0    # pial surface
LC_CORE  = 0.05   # mesh size in core (coarser)
LC_CORTEX = 0.025 # mesh size in cortex (finer, captures buckling)

# Material (Tallinen 2014 normalised: mu_core = 1)
MU_CORE    = 1.0
MU_CORTEX  = 30.0
NU         = 0.45

# Growth
G_MAX  = 1.5
N_STEPS = 50

# Solver
TOL      = 1e-6
MAX_ITER = 30


def build_material_fields(elements, cortex_mask, mu_cortex, mu_core, nu):
    """Assign per-element material parameters."""
    mu_field  = np.where(cortex_mask, mu_cortex, mu_core)
    _, lam_cortex = lame_parameters(mu_cortex, nu)
    _, lam_core   = lame_parameters(mu_core,   nu)
    lam_field = np.where(cortex_mask, lam_cortex, lam_core)
    return mu_field, lam_field


def analytical_fold_wavelength(t, mu_c, mu_s):
    """
    Analytical buckling wavelength for a thin stiff film on a soft substrate.
        lambda ≈ 2*pi*t * (mu_c / (3*mu_s))^(1/3)
    """
    return 2 * np.pi * t * (mu_c / (3 * mu_s)) ** (1.0 / 3.0)


def main():
    parser = argparse.ArgumentParser(description="Phase 1: 2D annular bilayer folding")
    parser.add_argument("--g-max",  type=float, default=G_MAX,   help="Max growth factor")
    parser.add_argument("--steps",  type=int,   default=N_STEPS, help="Number of load steps")
    parser.add_argument("--output", type=str,   default="output/phase1", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # --- Analytical prediction ---
    t = R_OUTER - R_MID
    lam_wave = analytical_fold_wavelength(t, MU_CORTEX, MU_CORE)
    n_folds_pred = int(np.round(2 * np.pi * R_MID / lam_wave))
    print(f"Analytical buckling wavelength: {lam_wave:.4f}")
    print(f"Predicted number of folds:      {n_folds_pred}")

    # --- Generate mesh ---
    print("\nGenerating mesh...")
    mesh_path = os.path.join(args.output, "annulus_2d.msh")
    nodes, elements, cortex_mask, fixed_dofs = annulus_2d.generate(
        r_inner=R_INNER, r_mid=R_MID, r_outer=R_OUTER,
        lc_core=LC_CORE, lc_cortex=LC_CORTEX,
        mesh_file=mesh_path,
    )
    print(f"  Nodes:    {len(nodes)}")
    print(f"  Elements: {len(elements)}  (cortex: {cortex_mask.sum()}, core: {(~cortex_mask).sum()})")
    print(f"  Fixed DOFs: {len(fixed_dofs)}")

    # Add small random perturbation to break symmetry and trigger buckling
    rng = np.random.default_rng(seed=42)
    noise = rng.uniform(-1e-4, 1e-4, size=nodes.shape)
    nodes_perturbed = nodes + noise

    # --- Material fields ---
    mu_field, lam_field = build_material_fields(elements, cortex_mask, MU_CORTEX, MU_CORE, NU)

    # --- Run simulation ---
    print(f"\nRunning simulation: g=1.0 -> {args.g_max} in {args.steps} steps")
    snapshots, g_values = run(
        nodes=nodes_perturbed,
        elements=elements,
        cortex_mask=cortex_mask,
        mu_field=mu_field,
        lam_field=lam_field,
        fixed_dofs=fixed_dofs,
        g_max=args.g_max,
        n_steps=args.steps,
        tol=TOL,
        max_iter=MAX_ITER,
    )

    # --- Save ---
    save_snapshots(snapshots, os.path.join(args.output, "snapshots.npz"))

    # --- Post-process ---
    print("\nPost-processing...")
    u_final = snapshots[-1]
    gi = gyrification_index_2d(nodes_perturbed, u_final, r_outer=R_OUTER)
    print(f"  Gyrification Index (GI): {gi:.4f}")

    # Plot initial and final states
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    u_zero = np.zeros(len(nodes) * 3)
    plot_2d(nodes_perturbed, elements, u_zero, cortex_mask,
            title="Initial (g=1.0)", ax=axes[0])
    plot_2d(nodes_perturbed, elements, u_final, cortex_mask,
            title=f"Final (g={args.g_max:.2f})  GI={gi:.3f}", ax=axes[1])
    fig.tight_layout()
    fig_path = os.path.join(args.output, "phase1_result.png")
    fig.savefig(fig_path, dpi=150)
    print(f"  Figure saved to {fig_path}")
    plt.show()


if __name__ == "__main__":
    main()
