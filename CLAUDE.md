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
| FEM backend | NumPy / SciPy / Numba + CuPy (custom) | Full control over EVE feedback loop; same stack as BrainGrowth |
| Geometry (phase 1) | 2D rect bilayer (Tallinen layout) | Validate physics first |
| Geometry (phase 2) | 3D spherical/ellipsoidal shell | Reproduce 3D folding |
| Geometry (phase 4) | MRI-derived fetal brain | For full reproduction |
| EVE model | Future extension | Integrated after base reproduction |

### Why not FEniCSx?

FEniCSx is a Python FEM library that handles assembly and solvers automatically.
It was rejected because:
- The EVE model requires tight feedback between deformation state and the growth
  field (Js → σ → F_g) at every load step. This sits outside FEniCSx's
  solver-centric abstraction and requires fighting the framework.
- Full transparency is needed to extend and debug the simulator.
- BrainGrowth (reference implementation) already demonstrates that
  NumPy/SciPy/Numba is sufficient for this class of problem.

## Phased Implementation Plan

### Phase 1 — 2D Bilayer Buckling (validation)
Goal: observe spontaneous buckling reproducing Tallinen 2014 Fig. 2A/2B.

**Done:**
- [x] Tallinen 2D physics — equations and geometry as specified below (model spec section)
- [x] Custom FEM in NumPy + Numba parallel assembly (no FEniCSx)
- [x] Explicit dynamic relaxation solver (primary); Newton-Raphson kept as alternative
- [x] Self-contact penalty E_c = 4Ka²(h-d)²/h
- [x] Domain width optimisation per g step (`optimize_domain_width_cst`)
- [x] GPU acceleration via CuPy (~16× speedup)
- [x] FIRE optimiser — 12–50k iters/step vs ~170k for fixed-damping DR
- [x] GI computation and visualisation

**Open:**
- [ ] Verify fold wavelength against the λ ≈ 2πt (μ_cortex / 3μ_core)^(1/3) prediction
      (only valid in the μ_cortex >> μ_core limit — not the equal-moduli case)

### Phase 2 — 3D Spherical/Ellipsoidal Brain
Goal: reproduce qualitative folding patterns from Tallinen 2014 Fig. 3/4.

**Done:**
- [x] 3D thick spherical shell mesh, R/2 ≤ |x| ≤ R — small brains, full shell,
      irregular tetrahedral mesh via Gmsh (`mesh/sphere_3d.py`). Mesh size near
      pial vs deep WM tunable (`mesh_size`, `mesh_size_factor_inner`).
- [x] Equal shear modulus μ for cortex and white matter (K = 5μ, ν ≈ 0.4 in 3D)
      — uniform `mu_field`, `K_3D = 5·MU` in `phase2_exploration.ipynb`.
- [x] Sigmoid growth profile g(y) with transversely isotropic tangential
      expansion g² — `sphere_3d.sigmoid_growth_shape()`; `Simulation` rescales
      per load step. 3D growth tensor `F_g = I + (g−1)(I − n⊗n)` via
      `plane_strain_growth=False`.
- [x] True outward surface normals — `elem_normals` per cortex tet (centroid-
      radial direction; exact for a sphere).
- [x] Inner-surface clamp at r = R/2 — `fixed_dofs` from mesh generator.
- [x] Random perturbation in g field to break symmetry — `g_perturb` knob on
      `Simulation`; for irregular meshes, mesh randomness is sufficient on its
      own, so the notebook uses `G_PERTURB = 0`.
- [x] Self-contact — node-face penalty (Tallinen p. 12671), CPU + GPU; opt-in
      via `pial_node_idx`/`pial_faces` to `Simulation`. Two modes: `'sharp'`
      (Tallinen literal 4Ka²(h−d/2)², force jumps at d=h) and `'smooth'`
      (Ka²(h−d)², decays smoothly to zero at d=h). GPU path uses a native
      CUDA kernel — no per-iter CPU↔GPU round-trip. Two GPU spatial-query
      algorithms (`contact_algorithm` knob on `Simulation`): `'hash'`
      (default; uniform spatial grid + `cp.argsort`/`cp.searchsorted`,
      ~2× faster than brute at default mesh, essential at Tallinen scale)
      and `'brute'` (all-pairs scan; kept as a fallback / parity oracle).
- [x] Ramp growth and visualise 3D folding — `phase2_exploration.ipynb` runs
      the full pipeline end-to-end and renders three napari surface layers
      (pial, cortex/WM interface, inner clamp) lifted to 4-D so the snapshot
      slider scrubs the time course.

**Open:**
- [ ] Compute 3D GI on the deformed pial surface and compare to paper
      (target GI ≈ 2.8 for R/T = 20, g² = 5). This is the main remaining
      quantitative-validation step. Phase 1 has `postprocess.py` for 2D GI;
      nothing equivalent exists for 3D yet.
- [ ] Large-brain patch geometry — 320 × 320 × 80 regular cubical mesh with
      periodic BCs along the patch edges; ≥ 8 element layers through cortex.
      Only needed to reproduce Fig. 4 specifically; the small-brain full
      shell already covers Fig. 3.
- [ ] (Optional) Shape index and rescaled mean curvature for richer
      quantitative validation — see Heuer et al. (2025) eLife 107138.
- [ ] (Optional) True surface normals for non-spherical geometries
      (ellipsoid). Current normals are exact only for a sphere; an ellipsoid
      would need analytic-or-kd-tree normals.

### Phase 3 — EVE Model Integration
Goal: replace Tallinen's uniform growth law with the biologically grounded EVE
model, enabling protomap-driven prediction of sulcus/gyrus positions.

Strategy: encode the protomap directly via reference mesh-column density
(each column = one radial glia fiber, each element = one segment). Each
element adds a fixed absolute volume Δa per step (the per-segment
equivolume postulate), giving a per-element growth-factor increment
Δg_elem = Δa / V_ref_elem — smaller elements grow more. The self-limiting
feedback emerges from mesh geometry: as columns spread apart under
deformation, fewer segments per unit current length means a lower local
growth rate per unit current area. No explicit feedback law needed.

- [ ] Add `generate_cst_nonuniform()` mesh variant — caller supplies an `xs` array
- [ ] Encode the protomap by reference column density in `xs`
- [ ] Per-element growth law: fixed Δa per step → Δg_elem = Δa / V_ref_elem
- [ ] Test: uniform protomap (uniform mesh) → recover Tallinen-like folding
- [ ] Test: non-uniform protomap (variable column density) → sulci/gyri at prescribed locations
- [ ] (Stage 3c) Add radial growth component; today's EVE setup is tangential-only
- [ ] Decide on simulation domain (bilayer vs. cortex-only) — deferred to after Phase 2

### Phase 4 — (Optional) MRI-derived Geometry
- [ ] Obtain fetal brain MRI segmentation
- [ ] Generate conforming mesh from segmentation
- [ ] Run full simulation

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

**Biological basis:**
- RG fibers span the full thickness of the cortex, from white matter to
  pial surface.
- During corticogenesis, neurons are generated in an **inside-out** sequence:
  deeper layers (VI) form first, superficial layers (II/III) form last.
- The "growth frontier" is always the **pial surface** — new cortical tissue
  is added at the outer boundary, layer by layer.

**Self-limiting feedback (emergent):**
Segments are fixed material points in the reference frame — they do not
multiply or migrate. As the pial surface stretches tangentially, the same
segments cover more current length, so the growth contribution per unit
*current* length decreases. Fast local growth → surface expands → segments
spread out → growth rate per unit current area drops. The system
self-limits without any explicit rate-control law.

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
- Assumes the elastic response is near-incompressible (K ≫ μ), so that
  natural and current element volumes track each other. Tallinen's K = 10³μ
  in 2D satisfies this.

## Known Deviations from Tallinen

Do not deviate from Tallinen's design without explicit permission. Any
deviation introduced as a workaround must be recorded here.


| Deviation | Where | Reason | Status |
|---|---|---|---|
| `g_perturb` noise in growth field | `solver.py` `run()`, notebook `G_PERTURB=0.0` | Was set to 0.005 as a workaround when DR was not converging; Tallinen uses only the point force | **Fixed** — `G_PERTURB=0.0` in notebook; parameter still exists in solver but defaults to 0 |
| Point-force timing | `solver.py` `run()` `point_force_steps=5` | Paper re-applies the trigger at every g step (then removes it before relaxation); we apply it only during the first 5 load steps. The seeded sulcus persists under continued growth, so we have not seen a need to re-trigger. | **Open** — not evaluated against paper output |

## Notes

- Whether to keep Tallinen's bilayer (cortex + subcortical core) or reduce to
  cortex-only domain under EVE is an open question — decide after Phase 2.
