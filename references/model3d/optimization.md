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

For each mesh and level, `samples` (`--samples`, 1 to 1,024, default 128)
caps the vertices sampled in each direction. Each direction must fit
`pair_budget` (`--pair-budget`, 1 to 20,000,000, default 2,000,000).
Multiply the smaller of the sample cap and the available vertex count on
one mesh by the triangle count on the other. Check both directions.
With 128 reduced vertices or more, the default reverse pass allows 15,625
source triangles. For 16,128 source triangles, set `--pair-budget 2064384`
to keep 128 samples. Lowering the sample count can miss more detail.

The silhouette check also has a work limit. `pixel_budget` (`--pixel-budget`,
1 to 20,000,000, default 4,000,000) caps raster tests for each mesh in each
view. The check counts pixels in each triangle's projected bounding box,
including repeated visits where triangles overlap. Exceeding either work
limit raises `MODEL3D_LOD_METRIC_BUDGET`. The report records the sample cap
and both work limits in `policy` and actual sample counts in each comparison.

Supported simplification is smooth untextured position-only geometry. Existing
normals require the explicit `regenerate_normals=True` policy. UVs, tangents,
colors, morphs, skins, animation and textured meshes need a richer backend and
are rejected. Distinct named meshes/material slots never merge. Intentional
open boundaries remain fixed with identical boundary edges. Optional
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
They include symmetric sampled vertex-to-triangle surface distances
and front/side/top pixel silhouette IoUs in one common per-pair viewport. Opposite
orthographic views have the same silhouette. Sampling and pixel resolution are
bounded; these measurements are not a continuous Hausdorff bound, all-view
silhouette guarantee or artistic approval. Metric inputs require nonflat stable
canonical geometry; unsupported numerical ranges fail with a structured code.

`export_lods` checks the report against the immutable receipt captured at
generation. It verifies mesh order and fingerprints, materials, samplers and
extension declarations on every level, the optional source snapshot and the
reloaded native source. Images and textures are rejected even if no material
references them. The snapshot must also be free of skinning, skeletons and
animation, as required by the CLI. The exporter applies the
recorded native limits to every GLB/glTF/OBJ export. The staged native source
is reloaded with the same limits (including `archive_bytes` and `archive_files`)
and its mesh hashes are compared before anything is published, so a source
bundle that the receipt's own limits cannot load is rejected. It then publishes
the assets and receipt in a new directory exclusively.
CLI imports retain immutable copies of the original files with LOD0.
Existing destinations are preserved.
`invalidated_derivatives` checks each dependency against the current mesh hash.
It returns IDs with missing or mismatched meshes and keeps rebuilt previews
valid across native reloads by hashing positions as little-endian float64 and
indices as little-endian uint32. Attributes and morphs use their portable
native storage types. The caller handles material and source
dependency invalidation, revisions, registry publication, archives and review
decisions.

Run the standalone additive command (central `model3d.py` integration is separate):

```bash
python scripts/model3d_optimization.py --input source.glb --destination output/new-lods \
  --cells 0.08 0.16 --source-version source-v1 --regenerate-normals \
  --max-distance 0.15 --min-silhouette-iou 0.85
```

Run `examples/model3d-optimization/demo.py --destination NEW_DIRECTORY` for a
one-meter procedural sphere with three actual levels and reimported measurements.
These are engineering fixtures, not production artwork approval. Full #48
acceptance still needs rich-attribute optimization, registry-level derivative
invalidation and integrated parent-program demonstrations; this bounded local
profile does not close #48 or parent #10.
