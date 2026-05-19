# Cortical Folding Simulation

## Project Goal

Reproduce the cortical folding simulation from Tallinen et al. (2014), PNAS:
"On the growth and form of cortical convolutions"
https://www.pnas.org/doi/10.1073/pnas.1406015111

Then extend it with a custom **EVE model** (Equivolume Expansion model).

## Reference Implementation

BrainGrowth (https://github.com/rousseau/BrainGrowth) is an open-source
implementation of similar work. We are NOT using it directly, but its
architecture (simulation.py, mechanics.py, growth.py, geometry.py) informs
how to structure our own code. It uses NumPy/SciPy/Numba — no FEM library.

## Physics Summary

The model is a bilayer elastic solid under differential growth:

- **Geometry**: thin stiff cortex (outer layer) bonded to a softer subcortical
  core (inner volume)
- **Growth**: the cortex expands tangentially by a growth factor `g` (starts
  at 1, ramps up to ~1.4–1.6); the core does not grow
- **Material**: both layers are Neo-Hookean hyperelastic solids
- **Instability**: when `g` exceeds a critical threshold, the bilayer buckles
  spontaneously — this is cortical folding (gyrification)
- **Key ratio**: cortex-to-core stiffness ratio controls fold wavelength

The deformation gradient is multiplicatively decomposed:
```
F = F_e · F_g
```
where F_g encodes growth and F_e drives elastic stress.

## Technical Decisions

| Question | Decision | Reason |
|---|---|---|
| Language | Python | User preference; speed not a bottleneck yet |
| FEM backend | NumPy / SciPy / Numba + CuPy (custom) | Full transparency for extending growth laws and debugging; same stack as BrainGrowth |
| Geometry (phase 1) | 2D rect bilayer (Tallinen layout) | Validate physics first |
| Geometry (phase 2) | 3D spherical/ellipsoidal shell | Reproduce 3D folding |
| EVE model | Future extension | Integrated after base reproduction |

## Phased Implementation Plan

### Phase 1 — 2D Bilayer Buckling (validation)

**Complete.** Reproduced Tallinen 2014 Fig. 2A/2B in a 2D plane-strain
rectangular bilayer. Established the foundations that Phase 2 and 3
build on: custom FEM in NumPy/Numba with parallel assembly, explicit
dynamic relaxation as the primary solver (Newton-Raphson kept as
alternative), Tallinen-style self-contact penalty, GPU acceleration via
CuPy (~16× speedup), the FIRE optimiser, and 2D gyrification-index
computation. Implementation in `scripts/run_phase1.py` and
`src/folding_simulation/` (reused across all phases). One optional open
item — verifying fold
wavelength against the λ ≈ 2πt (μ_cortex / 3μ_core)^(1/3) prediction —
is paper-applicable only in the μ_cortex ≫ μ_core limit, not the
equal-moduli regime we run.

### Phase 2 — 3D Spherical/Ellipsoidal Brain

**Substantially complete.** Reproduced qualitative folding patterns
from Tallinen 2014 Fig. 3 on a thick spherical shell (R/2 ≤ |x| ≤ R)
with an irregular tetrahedral mesh (`mesh/sphere_3d.py`). Built on
Phase 1's foundations and added the 3D-specific pieces: true outward
`elem_normals` per cortex tet, inner-surface clamp at r = R/2, sigmoid
growth profile `g(y)` (`sphere_3d.sigmoid_growth_shape`) with
transversely-isotropic tangential expansion `g²` via the 3D growth
tensor `F_g = I + (g−1)(I − n⊗n)` (`plane_strain_growth=False`), and
GPU-native node-face self-contact with two penalty modes (`'sharp'`
literal Tallinen / `'smooth'`) and two spatial-query algorithms
(`'hash'` default / `'brute'` fallback). 3D gyrification-index
computation (`compute_gi_3d` / `gi_per_snapshot`) lives in
`postprocess_3d.py`. End-to-end pipeline in
`notebooks/simple_sphere.ipynb` (simulation) plus
`notebooks/visualization.ipynb` (4-D napari surface rendering, radial-
fiber tracking, cross-section overlay, GM segment-length plot) for
snapshot scrubbing.

**Open:** Run the simulation through g² = 5 and verify GI ≈ 2.8
matches Tallinen's Fig. 3. The 3D GI computation is in place; what
remains is producing a full-trajectory simulation that reaches g² = 5
and reading off the value. Previously-listed optional items —
large-brain patch geometry, shape-index / curvedness metrics, and
ellipsoidal-shell support — are explicitly out of scope.

### Phase 3 — EVE Model Integration
Goal: replace Tallinen's uniform growth law with the biologically grounded EVE
model, enabling protomap-driven prediction of sulcus/gyrus positions.

Strategy: encode the protomap directly via reference mesh-column density
(each column = one radial glia fiber, each element = one segment). Each
element adds a fixed absolute volume Δa per step (the per-segment
equivolume postulate), giving a per-element growth-factor increment
Δg_elem = Δa / V_ref_elem — smaller elements grow more.

- [ ] Make an arbitrary-shape protomap.
- [ ] (Optional) Add a radial growth component — today's EVE setup is
      tangential-only, matching Tallinen.

## File Structure (target)

```
folding_simulation/
├── CLAUDE.md
├── pyproject.toml
├── mesh/
│   └── annulus_2d.py   # Gmsh mesh generation for 2D annular bilayer
├── scripts/
│   └── run_phase1.py   # Top-level simulation script for Phase 1
├── src/folding_simulation/
│   ├── material.py     # Neo-Hookean constitutive model (stress + tangent)
│   ├── growth.py       # Growth tensor F_g (uniform Tallinen; extensible for EVE)
│   ├── fem.py          # FEM assembly: residual and stiffness matrix
│   ├── solver.py       # Explicit DR (+ FIRE) and Newton-Raphson, incremental loading loop
│   ├── contact.py      # Tallinen self-contact penalty
│   └── postprocess.py  # GI computation, visualization
├── notebooks/          # Exploratory analysis and validation
└── tests/
    ├── test_material.py
    └── test_growth.py
```

## Tallinen 2014 — Exact Model Specification

This section records every implementation detail from the paper that affects
our reproduction. **Do not deviate from these without explicit justification.**

### Material Model (Eq. 1)

Neo-Hookean strain energy density:
```
W = (μ/2) * [Tr(F Fᵀ J^{-2/3}) - 3] + (K/2) * (J - 1)²
```
where J = det(F).

- **2D**: K = 10³ μ → nearly incompressible (ν ≈ 0.4995)
- **3D**: K = 5μ → modest compressibility (ν ≈ 0.4)
- **Shear modulus**: gray matter and white matter have the **same** μ.
  This is the key physical insight of the paper — equal stiffness leads
  to sulcification (cusped folds), NOT wrinkling (sinusoidal folds).

### Growth Tensor (Eqs. 2, 4)

Growth tensor (Eq. 4):
```
G = g·I + (1 - g)·n̂_s ⊗ n̂_s
```
where n̂_s is the outward surface normal. This is tangential growth —
grows in both tangential directions, does NOT grow in the normal direction.

Growth factor profile (Eq. 2) — a sigmoid in depth from the pial surface:
```
g(y) = 1 + α / (1 + exp(10·(y/T - 1)))
```
where:
- `y` = distance from the **pial (top) surface** in reference coordinates
- `T` = undeformed cortical thickness
- `α` = magnitude of expansion; g ≡ 1 + α at pial surface (y=0), g → 1 deep in white matter
- The factor 10 makes the sigmoid fairly sharp (transitions over ~20% of T)

**This is NOT a sharp binary step** — elements near the interface receive
intermediate g values from this sigmoid formula.

The deformation gradient decomposition (Eq. 3):
```
A = [x₁, x₂, x₃] = F · G · Â
```
where Â is the reference configuration matrix of a tetrahedron.
Equivalently: F_elastic = A · (G · Â)⁻¹, i.e., **F_e = F · G⁻¹**.

This matches our implementation: `F_e = F @ F_g_inv`.

### Surface Normal

n̂_s is the **true outward normal to the pial surface** at each element,
NOT the radial direction from the origin. For non-spherical geometries
(ellipsoid) these differ.

### Solver

- **Explicit dynamic relaxation** for quasistatic equilibration — damped
  second-order dynamics with physics-derived Δt = 0.05·a/√K, m = a², γ = 10m.
- **Self-contact**: penalty energy 4Ka²(h - d)² / h when separation d < h = a/3,
  giving a force 8Ka²(h - d)/h that pushes pial nodes away from the symmetry wall.
- **Perturbation**: random spatial variations in the growth field break symmetry.
  For irregular meshes the mesh itself provides sufficient randomness; in our
  2D regular mesh we use the corner point-force trigger instead.

### 2D Geometry

- Rectangular domain: gray matter on top, white matter below
- 150 × 600 nodes (width × depth)
- Plane-strain triangle elements (crossed triangles = 2 triangles per rectangle)
- Domain width = T (gray matter thickness); depth = 10T
- Top surface: **free**
- Lateral sides: **symmetric boundary conditions**
- Only half a sulcus/gyrus simulated (symmetry)
- At each tangential-expansion value, a downward force is applied to a
  surface node of a lateral boundary to initiate the sulcus; the force is
  then removed and the system is allowed to relax. (Paper, p. 12671.)
- NOT an annular geometry — Tallinen 2D is a flat rectangular strip

### 3D Geometry

- Thick spherical shell: outer radius R, inner radius Rᵢ = R/2
- Small brains: full spherical shell, irregular tetrahedral mesh (~2×10⁶ nodes)
- Large brains: patch of spherical shell, regular cubical mesh (320×320×80 nodes)
- Inner surface: **clamped** (all DOFs fixed)
- Large brain patches: **periodic boundary conditions** along edges
- Mesh density: ≥ 8 element layers through cortical thickness

### Key Parameters

| Parameter | Symbol | Value (2D) | Value (3D) |
|---|---|---|---|
| Gray matter shear modulus | μ | 1 (normalized) | 1 (normalized) |
| White matter shear modulus | μ | **same as gray** | **same as gray** |
| Bulk modulus | K | 10³μ (ν≈0.4995) | 5μ (ν≈0.4) |
| Cortex thickness | T | — | ~R/10 to R/20 |
| Inner radius | Rᵢ | — | R/2 |
| Max growth factor | g = 1+α | ~1.3–2.25 | ~√5 ≈ 2.24 |
| Sigmoid steepness | 10 in exp | fixed | fixed |

## EVE Model (Equivolume Expansion)

**Postulate:** each *segment* of a radial glia (RG) fiber produces the same
absolute volume per unit time. A fiber spans the cortex from white matter
to pial surface and is composed of many segments along its length; the
unit of equivolume production is the segment, not the whole fiber. The
production rate is fixed by cell biology — it is **invariant to how
stretched or compressed the segment becomes during gyrification**. In our
mesh, one segment corresponds to one element.

**Why this matters:**
The protomap — the initial spatial density of segments along the pial
surface — encodes the fate map of cortical areas set before folding begins.
By prescribing where segments are denser or sparser, one can program the
positions of specific gyri and sulci, linking molecular biology to
macroscopic fold morphology. This is a key capability that Tallinen 2014
lacks.

**Coupling to FEM solver (mesh-encoded):**

The protomap is encoded by the *reference* column density of the CST mesh
— denser columns where more fibers are present. Each element/segment adds
a fixed absolute area Δa per step. For an element with reference area
V_ref this is implemented as:
```
g_field[elem] += Δa / V_ref[elem]     each step
```
The increment uses the **reference** volume — this is what makes the
per-segment production rate invariant to elastic deformation, matching the
postulate. Smaller elements (regions of higher fiber density) therefore
get a larger per-step growth-factor increment. The remainder of the solver
path is unchanged — F_g is assembled from `g_field` element-wise as today.

Limitations of this initial setup:
- Tangential growth only (matches Tallinen); radial growth is a later refinement.

Side note on compressibility: the EVE update itself uses `V_ref` (a
constant) and works for any bulk modulus K. The near-incompressible
limit (K ≫ μ — Tallinen's K = 10³μ in 2D satisfies it) only matters for
*interpretation* — it keeps natural and current element volumes close,
so the implementation's reference-density encoding lines up with the
biological "current fiber density" intuition.

## Known Deviations from Tallinen

Do not deviate from Tallinen's design without explicit permission. Any
deviation introduced as a workaround must be recorded here.


| Deviation | Where | Reason | Status |
|---|---|---|---|
| `g_perturb` noise in growth field | `solver.py` `run()`, notebook `G_PERTURB=0.0` | Was set to 0.005 as a workaround when DR was not converging; Tallinen uses only the point force | **Fixed** — `G_PERTURB=0.0` in notebook; parameter still exists in solver but defaults to 0 |
| Point-force timing | `solver.py` `run()` `point_force_steps=5` | Paper re-applies the trigger at every g step (then removes it before relaxation); we apply it only during the first 5 load steps. The seeded sulcus persists under continued growth, so we have not seen a need to re-trigger. | **Open** — not evaluated against paper output |
| **Sided self-contact penalty** (`contact_sided='off' \| 'strict' \| 'soft_ramp' \| 'soft_plateau' \| 'soft_gate'`) | `kernels_gpu.py` `pial_contact_kernel` / `pial_contact_hash_kernel`, `contact.py` `pial_contact_force_3d`, `solver.py` (`contact_ref_side` plumbing + `precompute_ref_side` call at `Simulation.__init__`; legacy bool aliases). Notebook exposes `CONTACT_SIDED`. | Tallinen's penalty energy `4Ka²(h−d)²/h` is symmetric in `\|d\|` — once a pial node crosses a pial face, the symmetric force pushes it *further* away (its direction is `sign(d_signed)·n̂`, which flips after crossing) and beyond `\|d\|=h` there is no force at all. The symmetric formula has no concept of "right side". We added a precomputed `ref_side` mask (sign of reference-frame `d_signed` per `(node, face)` pair, ±1) and five selectable modes:<br>• `'off'` — paper-faithful Tallinen symmetric, default.<br>• `'strict'` — sided unbounded: `penetration = max(0, h − ref_side·d_signed)`, force `(2c/h)·K·a²·penetration · ref_side · n̂`. Wrong-side magnitude grows linearly with crossing depth. Diverges at high g when `ref_side` becomes stale relative to deformed-mesh topology.<br>• `'soft_ramp'` — sided direction with `penetration = h − \|d\|` (same magnitude as `'off'`). Bounded; no wrong-side action past `\|d\|=h`.<br>• `'soft_plateau'` — sided direction; correct side gets a triangular ramp, the *entire wrong side* gets a constant `penetration = h` (plateau at max magnitude `8Ka²`). Bounded *and* restores wrong-side nodes at arbitrary depth.<br>• `'soft_gate'` — sided direction; ramp on correct side, **zero** on the entire wrong side. Force is **discontinuous** at `d_eff = 0` (jumps from max to 0 across the face plane). Opt-in for isolating "prevent only, never recover" physics; not numerically friendly.<br>Bool aliases (`False → 'off'`, `True → 'strict'`) preserve old call sites and old checkpoints. | **Implemented** — default `'off'` is paper-faithful. `'strict'` matches the published 2014 form when nodes stay on the reference side. `'soft_plateau'` is the bounded substitute for `'strict'` that doesn't NaN at high g. `'soft_gate'` is opt-in only (discontinuity at face plane). Memory cost (any non-`'off'` mode): one `int8[n_pial,n_face]` `ref_side` mask (~176 MB on production mesh). Not described in Tallinen 2014 or 2016 — this whole entry is our extension. |
| **Stomakhin invertible Tallinen** (`material_model='tallinen_invertible'`) | `material.py` (new `material_model_int` dispatch + `model='tallinen_invertible'` branch in `pk1_stress` / `strain_energy_density`); `kernels_gpu.py` (`residual_tet_gpu` accepts `material_model` int and branches); `solver.py` (plumbs `material_model` through `Simulation.__init__` → `run` → `explicit_dr` → `_explicit_dr_gpu` → `_explicit_dr_tet_gpu` → kernel; CPU path raises NotImplementedError for non-Tallinen; warn-vs-abort logic in DR loop); notebook exposes `MATERIAL_MODEL`. | Tallinen 2016 NPhys SI §1.2 cites **Stomakhin, Howes, Schroeder, Teran (2012) "Energetically consistent invertible elasticity"** (ACM SCA) as ref [4] for handling `det F_e ≤ 0`. Tallinen's `J^{-2/3}` energy is undefined at `J ≤ 0`, so the kernel aborts on explicit-DR overshoot. The strict Stomakhin algorithm SVDs `F_e`, evaluates the energy on `Σ̃ = diag(σ₁, σ₂, \|σ₃\|)`, and applies a `sign(σ₃)` flip when rotating the principal-frame stress back. For Tallinen's invariant-only energy this collapses to a closed form: `c1 = μ·\|J\|^{−2/3}`, `c2 = K(\|J\|−1)·\|J\| − c1·I_C/3`, `P = c1·F + c2·F^{−T}` (the `sign(σ₃)` factor cancels with the `1/J` in `F^{−T}`). No SVD needed in the kernel. `\|J\|^{−2/3}` is C¹-regularised below `\|J\| = 0.05` to stay bounded across `J = 0`. Identical to `'tallinen'` for `J > 0`. | **Implemented (GPU only)** — opt-in via `material_model='tallinen_invertible'`. Default `'tallinen'` unchanged. FD-validated W ↔ P to round-off including `J < 0` and the regularised region; GPU/CPU parity to ~1e-15. CPU Numba kernels (`kernels.py`) still Tallinen-only; CPU path raises `NotImplementedError` for the invertible model. |
| **Bonet–Burton averaged nodal pressure** (`volumetric_smoothing='bonet_burton'`) | `kernels_gpu.py` (new `nodal_pressure_tet_gpu` Pass-1 kernel + new `vol_mode` / `p_node` / `J_e_cache` params on `residual_tet_gpu`); `solver.py` `_explicit_dr_tet_gpu` (allocates `_p_num_gpu`, `_p_node_gpu`, `_J_cache_gpu`; computes `_p_den_gpu` once from `vols_ref`; DR loop runs Pass 1 → CuPy reduction → modified Pass 2 when BB active); `_explicit_dr_gpu` raises NotImplementedError on CST + BB; `explicit_dr` translates `volumetric_smoothing` string to int; `Simulation` exposes `volumetric_smoothing`; save/load preserves it. Notebook exposes `VOLUMETRIC_SMOOTHING`. | Tallinen 2016 NPhys SI §1.2 cites **Bonet & Burton (1998) "A simple average nodal pressure tetrahedral element for incompressible and nearly incompressible dynamic explicit applications"** (CNME 14:437–449) as ref [5]. Linear tets exhibit volumetric locking under near-incompressible Tallinen energy (K = 5μ): the per-element constant pressure generates spurious stress that pushes neighboring elements toward inversion. BB replaces per-element `p_e = K(J_e − 1)` (or `K(\|J_e\|−1)·sign(J_e)` for `tallinen_invertible`) with a 4-node average of nodal-smoothed pressure, weighted by reference volume `V_ref`. Two-pass kernel: Pass 1 scatters `p_e · V_ref` to a per-node accumulator; reduction divides by `Σ V_ref` over the node star (mesh-only constant); Pass 2 reads the smoothed `p_node`, averages over the element's 4 nodes, and uses `p_smooth · J_e_cache` for the volumetric `c2` in place of `K(J−1)·J`. `vol_mode == 0` (default) is bit-for-bit identical to the no-BB code path. | **Implemented (GPU, 3D tet only)** — opt-in via `volumetric_smoothing='bonet_burton'`. Default `'none'` unchanged. Rigid-body invariance preserved (F=R yields exact zero residual). Single-tet sanity test: BB result matches no-BB to round-off (isolated tet has `p_smooth = p_e` by construction). Compatible with both `'tallinen'` and `'tallinen_invertible'` — Tallinen 2016 ran them together. CST and CPU paths raise `NotImplementedError`. |

## Notes

- Whether to keep Tallinen's bilayer (cortex + subcortical core) or reduce to
  cortex-only domain under EVE is an open question — decide after Phase 2.
