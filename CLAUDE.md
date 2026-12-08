# Cortical Folding Simulation

## Project Goal

A finite-element simulation of cortical folding, built on the model of
Tallinen et al. (2014), PNAS:
"On the growth and form of cortical convolutions"
https://www.pnas.org/doi/10.1073/pnas.1406015111

and extended with the **EVE model** (Equivolume Expansion model), in which
a protomap of radial-fibre density drives where the cortex grows.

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
| Language | Python | Readable and easy to extend |
| FEM backend | NumPy / SciPy / Numba + CuPy (custom) | Full transparency for extending growth laws and debugging; same stack as BrainGrowth |
| 2D geometry | Rectangular bilayer (Tallinen layout) | Validates the physics against Tallinen Fig. 2 |
| 3D geometry | Thick spherical shell, irregular tetrahedral mesh | Tallinen Fig. 3 layout |
| Growth field | Tallinen depth sigmoid × EVE fibre-density field | Protomap-driven fold placement |

## What the Code Provides

### 2D bilayer buckling

Tallinen 2014 Fig. 2A/2B in a 2D plane-strain rectangular bilayer:
custom FEM in NumPy/Numba with parallel assembly, explicit dynamic
relaxation as the primary solver (Newton-Raphson as an alternative),
Tallinen-style self-contact penalty, GPU acceleration via CuPy, the FIRE
optimiser, and 2D gyrification-index computation. Entry point:
`scripts/run_phase1.py`.

### 3D spherical shell

Qualitative folding patterns of Tallinen 2014 Fig. 3 on a thick spherical
shell (R/2 ≤ |x| ≤ R) with an irregular tetrahedral mesh
(`mesh/sphere_3d.py`): true outward `elem_normals` per cortex tet,
inner-surface clamp at r = R/2, sigmoid growth profile `g(y)`
(`sphere_3d.sigmoid_growth_shape`) with transversely-isotropic tangential
expansion `g²` via the 3D growth tensor `F_g = I + (g−1)(I − n⊗n)`
(`plane_strain_growth=False`), and GPU-native node-face self-contact with
two penalty modes (`'sharp'` literal Tallinen / `'smooth'`) and two
spatial-query algorithms (`'hash'` default / `'brute'` fallback). 3D
gyrification-index computation (`compute_gi_3d` / `gi_per_snapshot`)
lives in `postprocess_3d.py`. End-to-end example:
`notebooks/simple_sphere.ipynb`.

### EVE model with a protomap

The 3D shell with a fibre-density field ρ (radial fanning × a PNG
protomap painted onto one hemisphere, `protomap.py`) entering the growth
factor through the volumetric growth law (`growth.growth_factor_field`).
Single run: `notebooks/sphere_irregular_g.ipynb`. Many protomaps across
GPUs: `scripts/run_protomap_batch.py`.

## File Structure

```
folding_simulation/
├── CLAUDE.md
├── pyproject.toml
├── mesh/
│   ├── rect_2d.py      # 2D rectangular bilayer (Tallinen layout)
│   ├── annulus_2d.py   # 2D annular bilayer (Gmsh)
│   └── sphere_3d.py    # 3D thick spherical shell, irregular tets (Gmsh)
├── scripts/
│   ├── run_phase1.py          # 2D bilayer simulation
│   ├── run_protomap_batch.py  # 3D protomap runs, multi-GPU batch
│   └── diag_intersections.py  # self-intersection diagnostics
├── src/folding_simulation/
│   ├── material.py        # Neo-Hookean constitutive model (stress + tangent)
│   ├── growth.py          # Growth tensor F_g and per-element growth factor
│   ├── protomap.py        # PNG protomap → per-element modulation on a hemisphere
│   ├── fem.py             # FEM assembly: residual and stiffness matrix
│   ├── kernels.py         # Numba element kernels (CPU)
│   ├── kernels_gpu.py     # CuPy/CUDA element kernels (GPU)
│   ├── solver.py          # Explicit DR (+ FIRE) and Newton-Raphson, incremental loading loop
│   ├── contact.py         # Self-contact penalty (2D wall, 3D node-face)
│   ├── postprocess.py     # 2D GI computation, visualization
│   └── postprocess_3d.py  # 3D GI computation, surface extraction
├── notebooks/
│   ├── simple_sphere.ipynb        # 3D shell, Tallinen growth
│   └── sphere_irregular_g.ipynb   # 3D shell, EVE model with a protomap
└── tests/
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
stretched or compressed the segment becomes during gyrification**.

**Why this matters:**
The protomap — the initial spatial density of segments along the pial
surface — encodes the fate map of cortical areas set before folding begins.
By prescribing where segments are denser or sparser, one can program the
positions of specific gyri and sulci, linking molecular biology to
macroscopic fold morphology. This is a key capability that Tallinen 2014
lacks.

**Coupling to FEM solver:**

The local segment density is a per-element field ρ, defined on the
*reference* configuration:
```
ρ = (R / r)² × protomap        (normalised)
```
The first factor is the geometric fanning of radial fibres (density per
unit tangential area falls off as 1/r²); the second is the PNG protomap.
Tissue with more segments adds proportionally more volume. With the
tangential growth tensor, det F_g = g² in 3D, so the growth factor is
```
g = 1 + σ · ( √(1 + (G² − 1) · ρ) − 1 )
```
where σ is Tallinen's depth sigmoid (Eq. 2) and G is the global load
level, ramped from 1 to its final value. For fully cortical tissue
(σ = 1) the stress-free volume added per unit reference volume is
`g² − 1 = (G² − 1) · ρ`, i.e. proportional to ρ at every load level.
Where ρ ≡ 1 this is exactly Tallinen's Eq. 2. In plane strain
(det F_g = g) the law reduces to `g = 1 + (G − 1) · σ · ρ`.
Implemented in `growth.growth_factor_field`.

ρ and σ are fixed on the reference configuration — this is what makes
the production rate invariant to elastic deformation, matching the
postulate. The remainder of the solver path is unchanged — F_g is
assembled element-wise from the resulting growth-factor field.

Limitations:
- Tangential growth only (matches Tallinen); no radial growth component.

Side note on compressibility: the growth law uses reference quantities
only and works for any bulk modulus K. The near-incompressible limit
(K ≫ μ — Tallinen's K = 10³μ in 2D satisfies it) only matters for
*interpretation* — it keeps natural and current element volumes close,
so the reference-density encoding lines up with the biological "current
fiber density" intuition.

## Known Deviations from Tallinen

Do not deviate from Tallinen's design without explicit permission. Any
deviation introduced as a workaround must be recorded here.


| Deviation | Flag / location | Status |
|---|---|---|
| `g_perturb` noise in growth field | `Simulation(g_perturb=…)`; notebook `G_PERTURB` | **Opt-in**, default 0 (Tallinen uses only the point force). |
| Point-force timing | `solver.py:run()` `point_force_steps=5` | The paper re-applies the force at every g step; we apply it only during the first 5 load steps. The effect has not been evaluated against the paper's output. |
| Sided self-contact penalty | `Simulation(contact_sided=…)`: `'off'` \| `'strict'` \| `'soft_ramp'` \| `'soft_plateau'` \| `'soft_gate'`. Bool aliases accepted (`False`→`'off'`, `True`→`'strict'`). | **Opt-in**, default `'off'` = paper-faithful Tallinen 2014 symmetric. Other four modes are our extensions (not in Tallinen 2014/2016). See `contact.py:pial_contact_force_3d` docstring for the per-mode formula. Non-`'off'` modes allocate an extra `int8[n_pial, n_face]` `ref_side` mask. |
| Stomakhin invertible Tallinen | `Simulation(material_model='tallinen_invertible')` | **Opt-in (GPU only)**, default `'tallinen'`. Tallinen 2016 NPhys SI ref [4]. Closed-form `\|J\|`-extension for J ≤ 0 (no SVD in kernel); C¹-regularised below `\|J\| = 0.05`. Identical to `'tallinen'` for J > 0. CPU path raises `NotImplementedError`. See `material.py` module docstring. |
| Bonet–Burton averaged nodal pressure | `Simulation(volumetric_smoothing='bonet_burton')` | **Opt-in (GPU/tet only)**, default `'none'`. Tallinen 2016 NPhys SI ref [5]. Two-pass kernel: `nodal_pressure_tet_gpu` scatters `p_e·V_ref` to nodes, then reduction + modified `residual_tet_gpu` uses the smoothed pressure. Compatible with either `material_model` option. CST and CPU paths raise `NotImplementedError`. See `kernels_gpu.py:nodal_pressure_tet_gpu` docstring. |
| Best-state fallback on NaN/inversion | `_explicit_dr_tet_gpu._fallback_to_best` | **Always on.** When the DR loop hits NaN or `J≤0`, it returns the best state so far (`best_u_gpu`), accepted by the same `abs_res_norm < dr_abs_accept_tol` test the `max_iter` path uses, instead of aborting. Affects a trajectory only when such an event fires. |
| PNG-protomap (3D irregular-g notebook only) | `protomap_from_png()` in `protomap.py`; notebook `PROTOMAP_*` parameters | **Opt-in** (`PROTOMAP_PNG=None` disables it). Paints a 2D PNG onto one sphere hemisphere as a g modulation field. Three projections (orthographic / lambert / stereographic), six hemisphere axes, in-plane rotation. Not in Tallinen — used for protomap experiments. See `protomap.py` module docstring. |
| Volumetric growth law for the fibre-density field ρ | `Simulation(g_field_shape=σ, g_density_shape=ρ)`; `growth.py:growth_factor_field`; `sphere_irregular_g.ipynb`; `run_protomap_batch.py` | **Always on** whenever a density field ρ is supplied. `g = 1 + σ·(√(1 + (G²−1)·ρ) − 1)`, so the stress-free volume added at σ = 1, `g² − 1`, is ∝ ρ (det F_g = g² in 3D; in plane strain it reduces to `1 + (G−1)·σ·ρ`). σ = Tallinen Eq. 2 sigmoid, untouched; ρ = radial-density × protomap. Identical to Tallinen where ρ ≡ 1 or no ρ is supplied (e.g. `simple_sphere.ipynb`). ρ itself is not in Tallinen. Checkpoints saved without `g_density_shape` reload as `g = 1 + (G−1)·g_shape`. |
