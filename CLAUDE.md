# Cortical Folding Simulation

## Project Goal

Reproduce the cortical folding simulation from Tallinen et al. (2014), PNAS:
"On the growth and form of cortical convolutions"
https://www.pnas.org/doi/10.1073/pnas.1406015111

Then extend it with a custom **URG model** (Uniform Radial Growth model).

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
| FEM backend | NumPy / SciPy / Numba (custom) | Full control over URG feedback loop; same stack as BrainGrowth |
| Geometry (phase 1) | Idealized ellipsoid | Simpler starting point; validate physics first |
| Geometry (phase 2) | MRI-derived fetal brain | For full reproduction |
| Self-contact | Deferred | Complex; not needed to demonstrate folding |
| URG model | Future extension | Will be integrated after base reproduction |

### Why not FEniCSx?

FEniCSx is a Python FEM library that handles assembly and solvers automatically.
It was rejected because:
- The URG model requires tight feedback between deformation state and the growth
  field (Js → σ → F_g) at every load step. This sits outside FEniCSx's
  solver-centric abstraction and requires fighting the framework.
- Full transparency is needed to extend and debug the simulator.
- BrainGrowth (reference implementation) already demonstrates that
  NumPy/SciPy/Numba is sufficient for this class of problem.

## Phased Implementation Plan

### Phase 1 — 2D Bilayer Buckling (validation)
Goal: observe spontaneous buckling in a simple 2D annular geometry.

- [ ] Set up FEniCSx environment
- [ ] Create 2D annular mesh (cortex = outer ring, core = inner disk) with Gmsh
- [ ] Implement Neo-Hookean hyperelastic material in FEniCSx
- [ ] Implement tangential growth tensor F_g
- [ ] Incremental loading: ramp `g` from 1.0 to 1.5 in small steps
- [ ] Newton-Raphson solve at each step
- [ ] Visualize deformed mesh (PyVista or Matplotlib)
- [ ] Verify fold wavelength matches analytical prediction:
  `λ ≈ 2πt (μ_cortex / 3μ_core)^(1/3)`

### Phase 2 — 3D Ellipsoidal Brain
Goal: reproduce qualitative folding patterns from Tallinen 2014 Fig. 2.

- [ ] Create 3D ellipsoidal bilayer mesh with Gmsh
- [ ] Port Phase 1 solver to 3D (tetrahedral elements)
- [ ] Tune material parameters to match paper (μ_cortex/μ_core ≈ 30, ν ≈ 0.45)
- [ ] Ramp growth, visualize 3D folding
- [ ] Compute Gyrification Index (GI) and compare to paper
- [ ] (Optional) Compute shape index and rescaled mean curvature for richer
  quantitative validation — see Heuer et al. (2025) eLife 107138

### Phase 3 — URG Model Integration
Goal: replace Tallinen's uniform growth law with the biologically grounded URG
model, enabling protomap-driven prediction of sulcus/gyrus positions.

- [ ] Represent σ₀(x) as a scalar field on the pial surface mesh (the protomap)
- [ ] Track local surface area Jacobian Js(x,t) during deformation
- [ ] Implement σ(x,t) = σ₀(x) / Js(x,t) updated each load step
- [ ] Replace scalar growth factor `g` with spatially varying growth rate k·σ(x,t)
- [ ] Encode growth as inside-out: new cortical volume added at the pial surface,
  with both tangential and radial components
- [ ] Test: uniform σ₀ → should recover Tallinen-like folding
- [ ] Test: non-uniform σ₀ (protomap) → sulci/gyri appear at prescribed locations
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
│   ├── growth.py       # Growth tensor F_g (uniform Tallinen; extensible for URG)
│   ├── fem.py          # FEM assembly: residual and stiffness matrix
│   ├── solver.py       # Newton-Raphson + incremental loading loop
│   └── postprocess.py  # GI computation, visualization
├── notebooks/          # Exploratory analysis and validation
└── tests/
    ├── test_material.py
    └── test_growth.py
```

## Key Parameters (Tallinen 2014)

| Parameter | Symbol | Value |
|---|---|---|
| Cortex shear modulus | μ_c | ~1 (normalized) |
| Core shear modulus | μ_s | ~0.03 (ratio ~30:1) |
| Poisson ratio (both) | ν | ~0.45 (nearly incompressible) |
| Cortex thickness | t | ~1/10 of brain radius |
| Max growth factor | g | ~1.4–1.6 |

## URG Model (Uniform Radial Growth)

**Biological basis:**
- Radial glia (RG) fibers span the full thickness of the cortex, from the
  white matter surface to the pial surface.
- During corticogenesis, neurons are generated in an **inside-out** sequence:
  deeper layers (VI) form first, superficial layers (II/III) form last.
- The "growth frontier" is always the **pial surface** — new cortical tissue
  is added at the outer boundary, layer by layer.

**"Uniform" means:** every RG fiber generates the same volume `k` per time
step. The variation comes from fiber density σ, not from fiber behavior.

**Core variable:** σ(x, t) — RG fiber density at position x on the pial
surface at time t (fibers per unit length in 2D; per unit area in 3D).

**σ dynamics:** RG fibers are fixed in total number. As the pial surface
expands tangentially, the same fibers are distributed over more area:

```
σ(x, t) = σ₀(x) / Js(x, t)
```

where:
- `σ₀(x)` = initial fiber density (the **protomap**)
- `Js(x, t)` = local surface area Jacobian = current area / reference area

This is a **self-limiting negative feedback**: fast local growth → surface
expands → σ dilutes → growth slows.

**Local growth rate:**
```
dV/dt (x, t) = k · σ(x, t)
```

Growth has both **tangential and radial** components.

**Why this matters:**
σ₀(x) encodes the protomap — the fate map of cortical areas set before
folding begins. By prescribing σ₀, one can program the positions of specific
gyri and sulci, linking molecular biology to macroscopic fold morphology.
This is a key capability that Tallinen 2014 lacks.

**Coupling to FEM solver:**
At each load step, given the current deformed mesh:
1. Compute Js(x, t) from mesh deformation (surface area change at each node)
2. Update σ(x, t) = σ₀(x) / Js(x, t)
3. Compute local growth increment: Δg(x) = k · σ(x, t) · Δt
4. Assemble spatially varying growth tensor F_g(x) and pass to FEM solver

## Notes

- Self-contact is deferred but will eventually be needed for quantitatively
  accurate fold morphology.
- BrainGrowth uses Numba for performance without FEM; if FEniCSx proves
  limiting for extensions, switching to a NumPy/Numba custom solver is a
  viable fallback.
- Whether to keep Tallinen's bilayer (cortex + subcortical core) or reduce to
  cortex-only domain under URG is an open question — decide after Phase 2.
