# OpenCAD contracts and tool discovery

The OpenCAD contracts are four strict, versioned records for optional CAD work. This
foundation validates records and discovers optional tools. It does not run OpenSCAD or
FreeCAD, import B-Rep files, build recipes, or measure or repair a mesh.

```sh
python scripts/opencad.py capabilities
python scripts/opencad.py validate --file MANIFEST --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It looks tools up on `PATH`
(`HATCH_BLENDER`, a file path, overrides `blender`) and packages by their import specification. It
imports none of them, starts nothing and reports no installation path. Available means
found, not known to work.

`validate` needs `requirements-rig.txt`. It checks one record, then the size and SHA-256
of every file the record declares. Paths are relative to `--root`, which defaults to the
record's directory. It does not decode geometry or validate a record that another record
references, so it reports `geometry_inspected: false`. Failures print a JSON error to
stderr and exit with status 2.

## Records

Definitions live in `scripts/opencad_contracts.py`. `python scripts/generate_schemas.py`
writes the matching `profiles/opencad-*.schema.json` files, and CI runs it with `--check`.

| Kind | Contents | Rules beyond the schema |
| --- | --- | --- |
| `opencad-spec` | CAD source, dependencies, source basis and unit, typed parameters, tessellation tolerances, limits | Numeric values lie within their declared range. B-Rep sources and recipes need tolerances; OpenSCAD sources cannot declare them. |
| `opencad-build` | Input files, exact parameter values, tools, GLB or STEP artifacts, part counts and bounds | Artifact paths differ from each other and from every input. A mesh artifact needs a part inventory, and totals stay within the declared limits. |
| `opencad-inspection` | Topology counts, Euler characteristic, signed volume and bounds for the whole mesh and for each part | See below. |
| `opencad-tolerance-report` | Wall thickness, overhang and clearance: threshold, measurement and status | Each status follows from its measurement. The overall status is `failed` if any check failed, then `not-assessed` if any was not measured, otherwise `passed`. |

Every record may also carry `extensions`, a list of namespaced payload files as in the
Model3D records. `validate` checks those files but does not interpret them.

Geometry is recorded in canonical coordinates: `+Y` up, `+Z` forward, meters, radians.
`source_basis` uses the names accepted by `model3d_coordinates.conversion_matrix`, and
`opencad_contracts.UNIT_METERS` gives the matching `unit_scale`.

Inspection terms:

- `weld_tolerance_m` states how coincident vertices were treated, because it decides the
  other counts. Null means measured as indexed, zero means that exactly equal positions
  were merged, and a positive number is the merge distance. `vertices` is the count after
  merging, so it can be lower than `parts[].vertices` in the build record.
- `boundary_edges` have one triangle and `nonmanifold_edges` more than two.
  `inconsistent_winding_edges` have two triangles that run along the edge in the same
  direction. The three groups do not overlap.
- `self_intersections` counts intersecting triangle pairs. Null means not assessed.
- `euler_characteristic` equals `vertices - edges + triangles`.
- `watertight` means `boundary_edges` is zero.
- `two_manifold` requires `nonmanifold_edges` to be zero. That alone does not prove it,
  because two surfaces can share a single vertex.
- `signed_volume_m3` is a number only for a watertight, consistently wound mesh and null
  otherwise. A negative volume means that every face points inward.

Tolerance terms:

- `overhang.measured_rad` is the steepest angle of any downward-facing surface, measured
  from the build direction (`build_plate_normal`). A vertical wall is 0 and a flat ceiling
  is pi/2, so 60 degrees fails a 45 degree threshold. `area_fraction` is the share of the
  surface area above the threshold, and is above zero exactly when `measured_rad` is above
  `threshold_rad`.
- `clearance.minimum_m` is negative when the parts interfere.

A valid record is a consistent claim. It does not prove that a tool ran or that a
measurement is correct.
