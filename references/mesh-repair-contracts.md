# Mesh repair contracts

Two strict, versioned records describe mesh repair: `mesh-repair-spec` declares a bounded
sequence of operations, and `mesh-repair-report` records what a run measured before and
after. This foundation only validates records. No operation runs yet, and nothing here
reads or changes a mesh.

```sh
python scripts/mesh_repair.py capabilities
python scripts/mesh_repair.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the operations, all with
`available: false`, and the limits.

`validate` needs `requirements-rig.txt`. It checks one record, then the size and SHA-256
of every file the record declares. Paths are relative to `--root`, which defaults to the
record's directory. It does not decode geometry or validate a record that another record
references, so it reports `geometry_inspected: false`. Failures print a JSON error to
stderr and exit with status 2.

Definitions live in `scripts/mesh_repair_contracts.py`. `python scripts/generate_schemas.py`
writes the matching `profiles/mesh-repair-*.schema.json` files, and CI runs it with
`--check`. Lengths are in meters and angles in radians. Every field is required except
`extensions`, a list of namespaced payload files as in the Model3D records. `validate`
checks those files but does not interpret them.

## Spec

`limits` caps the vertices, triangles, voxel cells, memory and time of the whole run. No
value may exceed the ceilings that `capabilities` prints. `operations` holds one to five of these:

| Type | Fields |
| --- | --- |
| `fix_non_manifold` | `sliver_area_m2`: remove triangles at or below this area. `t_junction_tolerance_m`: how far a vertex may lie from the edge it splits. |
| `fill_holes` | `max_loop_edges`: leave longer loops open. `max_hole_area_m2`: leave larger holes open, or null for no area limit. `crease_angle_rad`: split a cap where the hole bends more than this. |
| `decimate_preserve_uv` | `target_ratio`: share of triangles to keep. `crease_angle_rad`: keep edges at least this sharp. `lock_uv_seams` and `lock_boundaries`: pin those edges. |
| `voxel_remesh` | `voxel_size_m`. `bounds_m`: the box the grid covers; a mesh that reaches outside it must be refused, not cropped. `smooth_iterations`. |
| `feature_diag` | `min_fillet_radius_m`: report sharper edges and smaller fillets. `coplanar_angle_rad`: pair triangles into a quad cage within this angle, or null for no cage. |

Each type appears at most once, in this order: `fix_non_manifold`, `fill_holes`, then
`decimate_preserve_uv` and `voxel_remesh` in either order, then `feature_diag`. Splitting
nonmanifold edges can open new holes, so it comes before filling. `feature_diag` changes
nothing and describes the final mesh, so it comes last. Voxel remeshing discards UVs, so
a decimation after it cannot set `lock_uv_seams`.

`mesh_repair_contracts.voxel_grid` gives the cells per axis: the extent divided by the
voxel size, rounded up, plus one empty cell on each side. A spec whose grid has more cells
than `limits.voxels` fails with `MODEL3D_TOPOLOGY_LIMIT`.

## Report

A report binds `source`, `output` and, if there was one, the `spec` by path, size and
SHA-256, and names the tools used. `operations` lists each type with its status and
`counts`, a small set of named whole numbers such as `loops_filled`.

A run stops at its first failure. Operations after it are `not-run`, the report's status
is `failed`, and `output` and `after` are null. A run of `feature_diag` alone has no
output, and its two sets of metrics are equal.

`before` and `after` hold the same metrics:

- `open_boundary_edges` have one triangle and `non_manifold_edges` more than two.
  `inconsistent_winding_edges` have two triangles that run along the edge in the same
  direction. The three groups do not overlap.
- `open_boundary_loops` counts the closed loops those boundary edges form. Null means the
  loops were not traced.
- `pinch_vertices` join two or more separate fans of triangles. Null means not measured.
- `degenerate_triangles` includes slivers. `duplicate_triangles` counts repeats, not the
  first occurrence.
- `self_intersections` counts intersecting triangle pairs. Null means not measured.
- `euler_characteristic` equals `vertices - edges + triangles`.
- `signed_volume_m3` may be a number only when every edge joins exactly two consistently
  wound triangles. A negative volume means that every face points inward.

`weld_tolerance_m` states how coincident vertices were treated in both sets, because it
decides the other counts. Null means measured as indexed, zero means that exactly equal
positions were merged, and a positive number is the merge distance. `vertices` is the
count after merging. A mesh split at its UV seams looks open when measured as indexed.

`volume_delta_m3` is the volume after minus the volume before, and null unless both were
measured.

A completed `fix_non_manifold`, `fill_holes` or `voxel_remesh` cannot leave nonmanifold
edges. `fix_non_manifold` must also have measured zero pinch vertices, and `voxel_remesh`
zero open edges. Holes may remain after `fill_holes`, because its limits can skip them.

A valid record is a consistent claim. It does not prove that an operation ran or that a
measurement is correct.
