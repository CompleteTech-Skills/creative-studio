# Explicit geometry optimization and LODs

`model3d_optimization.generate_lods` produces retained LOD0 plus two to five actual
reduced native `Geometry` values. It reuses the component-local vertex clustering
implementation preserved from commit `b1555e1`, together with the current native
topology, geometry, interchange and exclusive publication authorities. It never
changes source arrays. Each requested LOD must have fewer triangles than its
predecessor; an unsafe or ineffective grid fails explicitly.

Pass increasing `cell_sizes` in canonical meters, an explicit `source_version`,
`max_distance` and `min_silhouette_iou`. The default measured thresholds are 0.1m
and 0.85. These defaults suit the demonstration's one-meter object and must be
chosen explicitly for other scales. `budgets` bounds reduced vertices, triangles,
materials and texture pixels; `per_part` optionally bounds each named mesh.
Native hard memory/geometry limits are checked independently. Source LOD0 may
exceed an intended runtime budget but must fit native admission limits; every
reduced level must meet its selected runtime budget. No target-device label
silently replaces a numeric budget.

For each mesh and level, surface distance is bounded in both directions
(source to target and target to source) across referenced vertices and triangle
interiors using a deterministic Morton-ordered 4-ary AABB BVH with convexity,
orthogonal projection-patch, and iterative 1-to-4 subdivision bounds. Pruned
regions retain their certified upper bounds and any region exceeding
`max_distance` is refined rather than discarded inside the search tolerance, so
small raised spikes on unsampled vertices or holes and ridges inside triangles
cannot slip past `max_distance`. `distance_budget` (`--distance-budget`, 1 to
200,000,000, default 50,000,000) caps all point-to-triangle distance tests per
mesh direction (BVH queries, convexity checks, centroid checks and subdivision
bounds). BVH traversal batches live pair arrays against the native
`memory_bytes` limit. Subdivision reserves space for pending faces, their
children and temporary copies. If the queue cannot fit another split, the
comparison raises `RIG_LIMIT_MEMORY`. Distance bounds account for rounding
when shifting to a common origin, projecting onto edges and faces, and
subdividing triangles. A large coordinate span can therefore widen the reported
interval and prevent acceptance at a very tight distance limit. The comparison
rejects coordinates that lose precision during float64 conversion or scaling.

The silhouette check also has a work limit. `pixel_budget` (`--pixel-budget`,
1 to 20,000,000, default 4,000,000) caps raster tests for each mesh in each
view. The check counts pixels in each triangle's projected bounding box,
including repeated visits where triangles overlap. The rasterizer divides
large boxes into rows sized to fit `memory_bytes`. It raises `RIG_LIMIT_MEMORY`
if the masks, projected geometry and one row cannot fit. Exceeding either work
limit raises `MODEL3D_LOD_METRIC_BUDGET`. The report records both work limits
in `policy`, actual distance test counts in `distance_tests`, and the
symmetric upper bound (`surface_distance_max`), measured lower bound
(`surface_distance_lower_bound`), per-direction bounds
(`surface_distance_forward_max`, `surface_distance_reverse_max`), and search
tolerance (`surface_distance_tolerance`) in each comparison.

Supported simplification is smooth untextured position-only geometry. Existing
normals require the explicit `regenerate_normals=True` policy. UVs, tangents,
colors, morphs, skins, animation and textured meshes need a richer backend and
are rejected. OBJ imports for LODs require XYZ-only `v` records and reject
`#MRGB` vertex colors. Diffuse MTL materials are supported. Distinct named
meshes and material slots never merge. Intentional open boundaries remain
fixed with identical boundary edges. Optional
`protected_vertices={mesh_id: [indices]}` pins source attachment/feature vertices
exactly. Input positions must be exactly representable as float64, including
any protected coordinates supplied in a wider floating-point type.
Hard edges and facial semantics are not inferred from an unannotated mesh.

The remesher checks consistent manifold edges, vertex links, duplicate/degenerate
faces, component count, Euler characteristic per component and surviving-face
orientation. Local clustering faults (duplicate, degenerate or flipped faces,
non-manifold edges or links, boundary mismatches or leftover isolated vertices)
are repaired by splitting only the offending multi-vertex clusters while keeping
protected vertices fixed; grids that collapse a component or change its Euler
characteristic are still rejected. `repair_mesh` delegates the selected cleanup
and orientation flags to the existing native copy-based topology operations.
Hole filling remains the explicitly selected native
`fill_planar_hole` workflow. Robust self-intersection detection is unavailable.

Quality reports retain the selected distance/silhouette thresholds, normal
replacement policy, runtime/per-part budgets, protected indices and native limits.
They include symmetric spatially indexed surface-to-surface distance bounds over
referenced vertices and triangle interiors, before/after enclosed volumes for closed
meshes, and front/side/top pixel silhouette IoUs in one common per-pair viewport.
Only positions referenced by triangles contribute to the surface bounds,
distance queries and silhouette viewport. Isolated positions remain in the
native meshes and their dependency hashes. Reduced levels assign those vertices
a +Y unit normal because they have no incident faces. OBJ export is rejected
if the native OBJ reader cannot recover the isolated positions on reimport.
Opposite orthographic views have the same silhouette.

For closed, manifold, consistently wound meshes (including manifold vertex
links), `comparison.volume` (and `remesh.volume`, plus the per-level `volume`
summary when all parts have available volumes) records `available: true`, `closed: true`,
`unit: "cubic_meter"`, `source_m3`, `target_m3`, `delta_m3`, `relative_change`,
and `ratio`. When the rounding bound threatens the `1e-12` relative volume
tolerance, the comparison recomputes the shell or cavity volume with exact
arithmetic in face batches.
For multi-shell meshes, the comparison checks for surface
contact before using winding to classify nested cavities. Separate solids
add even with opposite windings. Intersecting, touching or ambiguously wound
shells record `closed: true` and `available: false`. The same applies when
shell classification exhausts its work budget. Each volume measurement
allows 5,000,000 units. Each candidate pair along the sweep axis, face box
test and winding contribution costs one unit. Each exact triangle separation
test costs 256 units. The part report explains why a volume is unavailable.
Open surfaces (or non-manifold / pinched / inconsistently
wound meshes) record `available: false`, `closed: false`, `delta_m3: null`,
`relative_change: null`, `ratio: null`, and a `reason` string.

**CAD and hard-edge parts:** vertex clustering averages vertices inside each
grid cell and can lose substantial volume on closed CAD parts with fine convex
features such as small fillets (for example, a plate with 3 mm fillets can pass
default distance and silhouette thresholds at coarser cells while losing ~19%
of its enclosed volume). Always inspect the recorded `volume` fields in
`lods.json`; for CAD or hard-edge mechanical parts that require tighter volume
and crease preservation, use a quadric-error / CAD-oriented mesh simplifier
rather than smooth vertex clustering.

The distance bound is computed within a finite relative/absolute search
tolerance and pixel resolution is bounded; these measurements are not an
all-view silhouette guarantee or artistic approval. Metric inputs require
nonflat stable canonical geometry in `[-1e10, 1e10]` meters; coordinates beyond
`1e10` meters or unsupported numerical ranges fail with a structured code.

`export_lods` checks the report against the immutable receipt captured at
generation. It verifies mesh order and fingerprints, materials, samplers and
extension declarations on every level, the optional source snapshot and the
reloaded native source. Images and textures are rejected even if no material
references them. The snapshot must also be free of skinning, skeletons and
animation, as required by the CLI. The exporter applies the
recorded native limits to every GLB/glTF/OBJ export. It reimports each staged
level, including LOD0, and compares each part to the original native LOD0
under the same distance, silhouette and work limits. GLB and glTF use float32
positions, so even a pinned or boundary vertex can round during export.
If an encoded comparison fails, the entire export is discarded.

The published `lods.json` and CLI output retain the native measurements in
`levels` and add `encoded.format` and `encoded.levels`. Each encoded level
records the SHA-256 of its `manifest.json`, vertex and triangle counts, a
volume summary and a `comparison` for each part under its original mesh ID.
The in-memory generation receipt stays unchanged. The staged native source
is reloaded with the same limits (including `archive_bytes` and `archive_files`)
and its mesh hashes are compared before anything is published, so a source
bundle that the receipt's own limits cannot load is rejected. It then publishes
the assets and receipt in a new directory exclusively.
CLI imports retain immutable copies of the original files with LOD0.
Existing destinations are preserved.
`invalidated_derivatives` checks each dependency against the current mesh hash.
It returns IDs with missing or mismatched meshes and keeps rebuilt previews
valid across native reloads by hashing positions as little-endian float64 and
indices as little-endian uint32. If a position cannot round-trip through
float64, hashing raises `RIG_GEOMETRY_PRECISION` so a lost edit cannot leave
a preview marked current. Attributes and morphs use their portable
native storage types. The caller handles material and source
dependency invalidation, revisions, registry publication, archives and review
decisions.

Run the standalone additive command (central `model3d.py` integration is separate):

```bash
python scripts/model3d_optimization.py --input source.glb --destination output/new-lods \
  --cells 0.08 0.16 --source-version source-v1 --regenerate-normals \
  --max-distance 0.15 --min-silhouette-iou 0.85
```

Run `python examples/model3d-optimization/demo.py --destination NEW_DIRECTORY` for a
one-meter procedural sphere with three actual levels and reimported measurements.
These are engineering fixtures, not production artwork approval. Full #48
acceptance still needs rich-attribute optimization, registry-level derivative
invalidation and integrated parent-program demonstrations; this bounded local
profile does not close #48 or parent #10.
