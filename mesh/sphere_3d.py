"""
3D thick spherical shell mesh (Tallinen 2014, Phase 2).

Generates an irregular tetrahedral mesh of the shell
    R/2 <= |x| <= R
using Gmsh's OpenCASCADE kernel (outer sphere minus inner sphere).

Returns the same kind of 8-tuple that the Phase 1 mesh helpers do, in the
exact form that `Simulation(...)` expects:

    nodes (N, 3) float64 — reference coordinates
    tets  (M, 4) int64   — connectivity, oriented with det(J) > 0
    cortex_mask (M,) bool — True for elements with centroid in the cortex band
    fixed_dofs  (n_fixed,) int64 — all 3 DOFs of inner-surface (|r|=R/2) nodes
    elem_normals (M, 3) float64 — exact outward unit normal per element
    pial_points  (P, 3) float64 — coordinates of outer-surface (pial) nodes
    pial_normals (P, 3) float64 — outward unit normals at pial samples
    T_field      (P,)   float64 — cortical thickness at each pial sample
                                   (uniform = T for a sphere)
"""

import numpy as np


def generate(
    R: float = 1.0,
    T: float = 0.1,
    mesh_size: float = 0.05,
    mesh_size_factor_inner: float = 2.0,
    seed: int | None = None,
    mesh_file: str | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """
    Build a thick spherical shell with irregular tetrahedra.

    Parameters
    ----------
    R                       : outer radius (pial surface)
    T                       : cortex thickness (band of "cortex" elements)
    mesh_size               : target element edge length near the pial surface
    mesh_size_factor_inner  : edge length deeper than 2T is mesh_size * this
                              (keeps ≥ a few layers through cortex while
                              coarsening the white matter interior).
    seed                    : optional Gmsh random seed for reproducibility
    mesh_file               : optional .msh path to write for debugging

    Returns
    -------
    (nodes, tets, cortex_mask, fixed_dofs,
     elem_normals, pial_points, pial_normals, T_field)
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # Use the Gmsh 4.x option names. `CharacteristicLength*` were aliases
        # in early 4.x and may be silently dead in later releases — that's why
        # changing `mesh_size` / `mesh_size_factor_inner` previously had no
        # effect on the generated mesh.
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size * 0.5)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size * mesh_size_factor_inner)
        # Disable the competing mesh-size sources so the Threshold size field
        # below is the sole source of truth. By default Gmsh uses sizes
        # attached to geometric points (`MeshSizeFromPoints`) and extends the
        # boundary mesh size inward (`MeshSizeExtendFromBoundary`); with the
        # OCC sphere kernel, those defaults override any user-supplied size
        # field, which is why our pial-distance Threshold field was being
        # ignored.
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        if seed is not None:
            gmsh.option.setNumber("Mesh.RandomSeed", float(seed))

        gmsh.model.add("sphere_shell")
        outer = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, R)
        inner = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, R / 2.0)
        shell, _ = gmsh.model.occ.cut([(3, outer)], [(3, inner)])
        gmsh.model.occ.synchronize()

        # Identify outer (pial) faces by geometry — OCC tag ids aren't stable.
        # We use a Distance + Threshold size field anchored on outer surfaces:
        # finer cells within T of the pial, coarser beyond 2T.
        # Both the outer and inner sphere surfaces are closed and centred on
        # the origin, so their centres of mass coincide at (0,0,0) and a
        # COM-based test can't distinguish them. The bounding-box span does:
        # outer ≈ 2R, inner ≈ R.
        outer_surfs: list[int] = []
        for dim, tag in gmsh.model.getEntities(2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
            span = max(xmax - xmin, ymax - ymin, zmax - zmin)
            if span > 1.5 * R:    # outer ≈ 2R, inner ≈ R
                outer_surfs.append(tag)
        if outer_surfs:
            df = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(df, "FacesList", outer_surfs)
            tf = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(tf, "InField", df)
            gmsh.model.mesh.field.setNumber(tf, "SizeMin", mesh_size)
            gmsh.model.mesh.field.setNumber(
                tf, "SizeMax", mesh_size * mesh_size_factor_inner)
            gmsh.model.mesh.field.setNumber(tf, "DistMin", T)
            gmsh.model.mesh.field.setNumber(tf, "DistMax", 2.0 * T)
            gmsh.model.mesh.field.setAsBackgroundMesh(tf)

        gmsh.model.mesh.generate(3)

        if mesh_file is not None:
            gmsh.write(mesh_file)

        # Nodes: tags are 1-based and may be non-contiguous → build tag→row map
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        nodes = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        tag2row = np.zeros(int(node_tags.max()) + 1, dtype=np.int64)
        tag2row[np.asarray(node_tags, dtype=np.int64)] = np.arange(len(node_tags))

        # Tetrahedra (Gmsh element type 4)
        etypes, _, econns = gmsh.model.mesh.getElements(dim=3)
        etypes = list(etypes)
        if 4 not in etypes:
            raise RuntimeError("Gmsh produced no tetrahedra (type 4).")
        tet_conn = np.asarray(econns[etypes.index(4)], dtype=np.int64).reshape(-1, 4)
        tets = tag2row[tet_conn].astype(np.int64)
    finally:
        gmsh.finalize()

    # Right-hand element orientation (det(J) > 0)
    tets = _fix_orientations(nodes, tets)

    # Per-element radial outward normal — exact for a sphere.
    centroids = nodes[tets].mean(axis=1)
    r_c = np.linalg.norm(centroids, axis=1)
    elem_normals = centroids / r_c[:, None]

    # Cortex band: elements whose centroid sits within T of the pial surface.
    cortex_mask = (R - r_c) < T

    # Inner-surface clamp.  Tolerance is half a typical edge — enough to absorb
    # floating-point noise without grabbing interior nodes.
    r_node = np.linalg.norm(nodes, axis=1)
    tol = mesh_size * 0.5
    inner = np.where(np.abs(r_node - R / 2.0) < tol)[0]
    fixed_dofs = np.concatenate([3 * inner + d for d in (0, 1, 2)]).astype(np.int64)
    fixed_dofs.sort()

    # Pial samples (for the kd-tree growth path; the sphere driver uses the
    # analytic shortcut instead, but ellipsoid will need these).
    pial = np.where(np.abs(r_node - R) < tol)[0]
    pial_points = nodes[pial]
    pial_norms = np.linalg.norm(pial_points, axis=1, keepdims=True)
    pial_normals = pial_points / np.where(pial_norms < 1e-14, 1.0, pial_norms)
    T_field = np.full(len(pial), T, dtype=np.float64)

    return (
        nodes,
        tets,
        cortex_mask,
        fixed_dofs,
        elem_normals,
        pial_points,
        pial_normals,
        T_field,
    )


def _fix_orientations(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Swap nodes 0↔1 on any tet whose signed volume is negative."""
    X = nodes[elements]
    e1 = X[:, 1] - X[:, 0]
    e2 = X[:, 2] - X[:, 0]
    e3 = X[:, 3] - X[:, 0]
    det = (e1 * np.cross(e2, e3)).sum(axis=1)
    neg = det < 0
    if neg.any():
        elements = elements.copy()
        elements[neg, 0], elements[neg, 1] = (
            elements[neg, 1].copy(), elements[neg, 0].copy())
    return elements


def sigmoid_growth_shape(
    nodes: np.ndarray,
    tets: np.ndarray,
    R: float,
    T: float,
    sharpness: float = 10.0,
    binary: bool = False,
) -> np.ndarray:
    """
    Tallinen-style sigmoid growth profile (Eq. 2) for a spherical shell.

    Returns the *shape* of the field, normalised to [0, 1]:
        g_shape(elem) = 1 / (1 + exp(sharpness * (y/T - 1)))
    where y = R - |centroid| is the reference depth from the pial surface.

    `sharpness` defaults to 10.0 (Tallinen Eq. 2). Larger values make the
    GM→WM transition sharper (e.g. 100 approximates a step).

    When `binary=True`, the smooth sigmoid is replaced by a hard step
    at y = T: `g_shape = 1.0` for y < T, `0.0` otherwise. `sharpness`
    is ignored in that case.

    The Simulation class assembles the full per-step growth field as
        g_field = 1 + (g_target - 1) * g_shape
    so passing this g_shape via `g_field_shape=` recovers exactly Eq. 2 with
    α = g_target − 1.
    """
    centroids = nodes[tets].mean(axis=1)
    y = R - np.linalg.norm(centroids, axis=1)
    if binary:
        return (y < T).astype(np.float64)
    return 1.0 / (1.0 + np.exp(sharpness * (y / T - 1.0)))


def sector_modulated_g_shape(
    nodes: np.ndarray,
    tets: np.ndarray,
    R: float,
    T: float,
    curve_dirs: np.ndarray,
    half_angle_rad: float,
    factor: float,
    sharpness: float = 10.0,
    binary: bool = False,
) -> np.ndarray:
    """
    Sigmoid growth profile with a sector modulation along a sphere-surface curve.

    Computes the standard Tallinen sigmoid g_shape, then multiplies it by
    `factor` inside a "tube" of half-angle `half_angle_rad` around a curve
    on the sphere surface defined by `curve_dirs`. The tube is the set of
    points within angular distance `half_angle_rad` of any curve sample.

    Parameters
    ----------
    nodes, tets, R, T, sharpness, binary : as in `sigmoid_growth_shape`.
    curve_dirs : (N_curve, 3) unit vectors sampling the curve on the sphere
        surface. Each row is a direction in the reference frame.
    half_angle_rad : tube thickness (solid-angle half-angle) in radians.
    factor : multiplier applied to g_shape inside the tube. `1.0` disables
        the modulation (returns the plain sigmoid).

    Returns
    -------
    g_shape : (n_elements,) with the sigmoid radial profile multiplied by
        `factor` for elements whose centroid direction lies within
        `half_angle_rad` of the curve, and unchanged elsewhere.
    """
    g_shape = sigmoid_growth_shape(nodes, tets, R, T,
                                   sharpness=sharpness, binary=binary)
    if factor == 1.0 or len(curve_dirs) == 0:
        return g_shape

    centroids = nodes[tets].mean(axis=1)
    centroid_dirs = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)

    # Angular distance to closest curve sample = arccos of max dot product.
    cos_dist  = centroid_dirs @ curve_dirs.T              # (n_elem, N_curve)
    max_cos   = cos_dist.max(axis=1)                      # (n_elem,)
    in_region = max_cos > np.cos(half_angle_rad)

    g_shape = g_shape.copy()
    g_shape[in_region] *= factor
    return g_shape
