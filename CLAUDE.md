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


| Deviation | Flag / location | Status |
|---|---|---|
| `g_perturb` noise in growth field | `Simulation(g_perturb=…)`; notebook `G_PERTURB` | **Fixed**: defaults to 0 (Tallinen uses only the point force). |
| Point-force timing | `solver.py:run()` `point_force_steps=5` | **Open**: paper re-applies at every g step; we apply only during the first 5. Not evaluated against paper output. |
| Sided self-contact penalty | `Simulation(contact_sided=…)`: `'off'` \| `'strict'` \| `'soft_ramp'` \| `'soft_plateau'` \| `'soft_gate'`. Bool aliases accepted (`False`→`'off'`, `True`→`'strict'`). | **Opt-in**, default `'off'` = paper-faithful Tallinen 2014 symmetric. Other four modes are our extensions (not in Tallinen 2014/2016). See `contact.py:pial_contact_force_3d` docstring for the per-mode formula. Non-`'off'` modes allocate an extra `int8[n_pial, n_face]` `ref_side` mask. |
| Stomakhin invertible Tallinen | `Simulation(material_model='tallinen_invertible')` | **Opt-in (GPU only)**, default `'tallinen'`. Tallinen 2016 NPhys SI ref [4]. Closed-form `\|J\|`-extension for J ≤ 0 (no SVD in kernel); C¹-regularised below `\|J\| = 0.05`. Identical to `'tallinen'` for J > 0. CPU path raises `NotImplementedError`. See `material.py` module docstring. |
| Bonet–Burton averaged nodal pressure | `Simulation(volumetric_smoothing='bonet_burton')` | **Opt-in (GPU/tet only)**, default `'none'`. Tallinen 2016 NPhys SI ref [5]. Two-pass kernel: `nodal_pressure_tet_gpu` scatters `p_e·V_ref` to nodes, then reduction + modified `residual_tet_gpu` uses the smoothed pressure. Compatible with either `material_model` option. CST and CPU paths raise `NotImplementedError`. See `kernels_gpu.py:nodal_pressure_tet_gpu` docstring. |
| Best-state fallback on NaN/inversion | `_explicit_dr_tet_gpu._fallback_to_best` | **Behaviour change** (not opt-in). When the DR loop hits NaN or `J≤0` and would have aborted, it now returns `best_u_gpu` with the same `abs_res_norm < dr_abs_accept_tol` test the `max_iter` path uses. Replaces the previous `return (u_gpu, False)`. Trajectory differs from pre-change only when an abort fires. |
| PNG-protomap (3D irregular-g notebook only) | `protomap_from_png()` in `protomap.py`; notebook `PROTOMAP_*` parameters | **Opt-in**, default `PROTOMAP_PNG=None`. Paints a 2D PNG onto one sphere hemisphere as a g modulation field. Three projections (orthographic / lambert / stereographic), six hemisphere axes, in-plane rotation. Not in Tallinen — used for protomap experiments. See `protomap.py` module docstring. |

## Notes

- Whether to keep Tallinen's bilayer (cortex + subcortical core) or reduce to
  cortex-only domain under EVE is an open question — decide after Phase 2.
