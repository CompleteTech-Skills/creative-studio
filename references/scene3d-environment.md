# Scene3D generated environments

`scene3d_environment.plan(recipe)` builds deterministic, bounded real triangle
meshes before publishing anything. `create_environment(destination, recipe)`
creates a first project, and `apply_recipe(source, destination, scene_path,
recipe, policy='preserve')` publishes an immutable validated snapshot using the
existing Scene3D snapshot service. Destinations must be new directories.

A recipe contains exactly `id`, `version` (currently integer 1), `seed`
(unsigned 32-bit integer), `generator`, `parameters`, and `budget` (maximum
emitted nodes). Published recipe IDs start with a lowercase letter, contain
only lowercase ASCII letters, digits, and hyphens, and fit within 46 characters.
Individual generators can impose shorter limits. Within a generator implementation,
the same recipe produces the same geometry and node IDs.
`primitive` accepts `kind` and `dimensions`; the available kinds are box, plane,
cylinder, cone, sphere, capsule, torus, stairs, ramp, pipe, beam, platform, door,
window, polygon, extrude, and curve (capped straight spans).

For `polygon` and `extrude`, `dimensions.points` is the outer XZ ring and
optional `dimensions.holes` is a list of inner XZ rings. For example, these
dimensions extrude a 4 m square floor with a 2 m square through-opening.

```json
{"points":[[0,0],[4,0],[4,4],[0,4]],"holes":[[[1,1],[3,1],[3,3],[1,3]]],"height":0.25}
```

Each ring has at least three corners, implicit closure and either winding.
Convex and concave rings share a limit of 256 corners in total. Coordinates
must be finite and between -10000 m and 10000 m. Holes must lie strictly inside
the outline. Touching, crossing, self-intersecting or nested rings fail
validation. The planar polygon faces point up. Extrusion produces two caps and
walls along every outline and hole edge. An empty hole list is equivalent to
omitting it.

The outline and each hole have these numerical limits.

| Quantity | Must exceed | Error (`SCENE3D_EDIT`) |
| --- | --- | --- |
| Length of each edge, including the closing edge | `1e-8` m | `Polygon has a collinear or repeated corner.` |
| Absolute XZ cross product of the two edges at each corner (twice the corner triangle area) | `1e-10` m² | `Polygon has a collinear or repeated corner.` |
| Absolute doubled area of each ring | `1e-10` m² | `Polygon ring has no area.` |

Every emitted mesh triangle, including extrusion walls, must have doubled
area greater than `1e-12` m² (triangle area greater than `5e-13` m²).
An extrusion wall triangle's doubled area is the profile edge length times
the extrusion height. Mesh validation reports `SCENE3D_GEOMETRY` and
`Degenerate geometry.` for triangles at or below the floor.

Even with disjoint rings that meet the limits above, a narrow gap can leave a
cap the triangulator cannot emit above the triangle area floor. When clipping
hole-free outlines, candidate ears must also exceed `1e-10` m² in doubled
area. Cap clipping failures produce `SCENE3D_EDIT` with `Polygon cannot be
triangulated without degeneracy.` or `Polygon cap has a degenerate final
triangle.` If a hole cannot be connected to the boundary for clipping, the
same code reports `Polygon hole cannot be connected without degeneracy.`

Winding and ring validation share a signed area computed relative to the first
corner. Ring validation and cap clipping use exact arithmetic on the input
float coordinates when rounding could change a sign or a comparison to an
area threshold. Each cap triangle must also pass the floating-point normal
check. If rounding previously changed the winding or choice of diagonal,
regenerating a hole-free recipe can change its OBJ bytes and generated asset
ID. Saved snapshots retain their original meshes and asset IDs.

The issue #61 tests in `test_rig_scene3d_environment` measure cap area, signed
volume, opening clearance and manifold edge incidence, including a 40 µm square
with a 36 µm through-hole and a cap area of 304 µm². They also exercise the
shared vertex budget, invalid ring relationships, persisted recipe and geometry
reopening, and atomic rejection of an invalid edited recipe.

Odd-ring capsules normally have a full-radius ring at each equator. If the
cylinder is so short that its triangles would fail the mesh area check, they
instead share one centered equator; the poles still retain the requested height.
At exactly twice the radius the equator is also shared.

`apply_recipes(source, destination, scene_path, recipes, offsets=None, parents=None)`
prepares up to sixteen distinct named recipes and publishes one snapshot. A
failure anywhere publishes nothing. Optional maps select recipe IDs: offsets are
local three-vectors and parents are exact node IDs (including earlier batch
outputs). Placements are recorded beside each persisted recipe. Omitting a
placement entry keeps that recipe's stored value. For a new recipe, the defaults
are a zero offset and the scene root. A map entry of `None` explicitly restores
the corresponding default. The singular `apply_recipe` uses the same rules for
its `offset` and `parent` keyword arguments. One batch increments the scene
revision once. `create_environments(destination, recipes,
offsets=None, parents=None)` constructs a first project through this batch API.

Meshes use meters, right-handed Y-up coordinates and counterclockwise exterior
triangles. OBJ resources contain actual triangles and explicit flat normals.
Texture coordinates are written only when the mesh has authored UVs, such as
`planar_uv` terrain; none are invented. Without authored UVs, the native importer
shares corners when their position indices match and their face normals match
after rounding to nine decimals. Coplanar faces can still split through rounding;
the default box imports with 24 vertices.

`rooms`, `workshop`, `fantasy`, and `science-fiction` accept room count,
width/depth/height, wall thickness, door width/height, a windows boolean, an
`external_door` boolean (default false), and optional `wall_openings` overrides.
An external door creates a real entrance through the first end wall; internal
shared partitions retain their connected-room doors. Adjacent rooms share an
actual partition with an opening. Window and doorway voids contain no wall
triangles. Fantasy adds editable tower meshes; science-fiction adds editable
structural beams. These basic variations do not claim the complete themed
asset/material catalogs requested by issue #61.

### Per-wall openings (`wall_openings`)

Pass `parameters.wall_openings` as an object mapping wall identifiers to lists
of rectangular openings. Omitting `wall_openings` (or passing `{}`) keeps the
existing defaults and node names unchanged. An empty list `[]` clears all
openings on that wall.

| Wall identifier | Orientation | Span (local `+X`) | Height (local `+Y`) | Position / rotation | Floor-relative coordinates |
| --- | --- | --- | --- | --- | --- |
| `outer-{i}-{side}` (`i` in `0..rooms-1`, `side` in `-1, 1`) | XY plane, normal along Z | `width` (`world_x = i*w - w/2 + x`) | `height` (`world_y = y`) | `[i*w, 0, side*d/2]`, identity | `x` from left edge along `+X`, `y` above floor |
| `partition-{i}` (`i` in `0..rooms`) | YZ plane, normal along X | `depth` (`world_z = d/2 - x`) | `height` (`world_y = y`) | `[(i-0.5)*w, 0, 0]`, `[0, sqrt(0.5), 0, sqrt(0.5)]` | `x` from `+Z` edge along `-Z`, `y` above floor |

Each opening object requires exact keys `x`, `y`, `width`, and `height` as
finite numbers (not booleans): `x >= 0`, `y >= 0`, `width > 0`, `height > 0`,
`x + width <= span`, and `y + height <= height`. Validation rejects with
`SCENE3D_LAYOUT`:

- Unknown wall identifiers, non-object `wall_openings`, non-list opening lists,
  or more than 32 openings on a wall.
- Overlapping or out-of-bounds openings, or openings that remove an entire wall.
- Internal partitions (`0 < i < rooms`) without at least one usable floor-level
  opening (`y == 0` with `x >= thickness/2` and `x + width <= depth - thickness/2`).
- Conflicting requests: explicit `windows: false` with non-empty outer wall
  openings, explicit `external_door: false` with non-empty `partition-0`
  openings, or explicit `external_door: true` with empty `partition-0` openings.
- Node, per-wall tessellation (1,024 solid cells), or aggregate triangle
  (200,000) budgets exceeded before any wall mesh is constructed.

Example asymmetric two-room recipe (offset external door on `partition-0`,
offset internal doorway on `partition-1`, solid back wall on room 0, and
different window sills on the remaining outer walls):

```json
{
  "id": "asymmetric-house",
  "version": 1,
  "seed": 7,
  "generator": "rooms",
  "budget": 32,
  "parameters": {
    "rooms": 2,
    "width": 6,
    "depth": 5,
    "height": 3,
    "thickness": 0.2,
    "wall_openings": {
      "outer-0-1": [{"x": 1.0, "y": 1.1, "width": 1.4, "height": 1.2}],
      "outer-0--1": [],
      "outer-1-1": [{"x": 3.5, "y": 0.9, "width": 1.5, "height": 1.4}],
      "outer-1--1": [{"x": 0.8, "y": 1.5, "width": 1.0, "height": 1.0}],
      "partition-0": [{"x": 0.6, "y": 0, "width": 1.1, "height": 2.2}],
      "partition-1": [{"x": 3.2, "y": 0, "width": 1.2, "height": 2.2}]
    }
  }
}
```

`terrain` accepts width/depth, resolution, elevation, optional exact heights,
maximum slope in degrees, smoothing iterations, explicit elevation edits,
mask/target grids, LOD strides, paths (points/width/elevation),
bounded seeded tree scatter, and optional planar UVs. Height queries use the
actual emitted triangular surface. A supplied slope limit is clamped against both triangles
of every cell, and checked again before publication after path/height edits.
Elevation edits use exact grid coordinates and explicit bounds. Mask weights in
[0,1] blend the actual elevations toward a bounded target. Both operations reject
invalid slopes atomically and preserve the original heightfield on failure.
Optional LOD strides must divide the grid interval count; each LOD samples exact
existing vertices, persists as a separate mesh asset, and stays in the hash-bound
asset dependency closure. Maximum four LOD levels and the aggregate triangle
budget include all coarse meshes.

Terrain scatter keeps the existing editable trunk-and-crown trees when
`scatter_primitive` is omitted. To scatter another editable primitive, set
`scatter_primitive` to an object with a `kind` and `dimensions`, using the same
primitive kinds and dimension names as the `primitive` generator. For example,
this places seeded cylinder props on the heightfield:

```json
{"id":"terrain-props","version":1,"seed":17,"generator":"terrain","budget":80,"parameters":{"width":12,"depth":12,"resolution":8,"scatter_count":12,"spacing":1.5,"scatter_slope":25,"exclusions":[[-2,-2,2,2]],"scatter_primitive":{"kind":"cylinder","dimensions":{"radius":0.3,"height":1.2,"segments":8}}}}
```

The primitive is built and validated once from its bounded dimensions. Placement
clearance comes from its actual local XZ bounds, and its lowest local Y point is
offset to the sampled terrain surface. The scatter solver checks slope at the
candidate origin and the corners of a conservative square covering the prop's
XZ bounds; spacing, exclusions, seed and retry limits also account for the full
prop footprint. Each prop has a stable recipe-derived child ID. Node and
aggregate triangle budgets are checked before multiplying the mesh across the
requested scatter count; an invalid primitive, impossible layout or exhausted
budget rejects the recipe before any project is published.

Set `parameters.planar_uv` to `true` to map the whole ground footprint into
one texture tile. Native U increases with +X and V with +Z, with both axes
spanning [0, 1]. The stored OBJ uses bottom-left V, which the native importer
converts to glTF V. Each LOD uses the same coordinates at its shared vertices.
The option defaults to `false`; omitting it and passing `false` write the same
assets, without texture coordinates.
`test_saved_planar_terrain_uvs_match_lods_and_native_obj_import` verifies the
saved boolean, unchanged assets for explicit `false`, shared ground/LOD UVs,
and actual GLB/glTF native roundtrips with preserved triangles. It rejects
non-boolean recipe options before publication. With `HATCH_RIG_INTEROP_TEST=1`,
`test_khronos_accepts_saved_planar_ground_and_lod_transports` also runs the
independent Khronos validator on both formats for the ground and each saved LOD.

Tree placement checks complete crown footprint clearance at the boundary and
exclusions and uses a grid index for minimum-distance tests. Spacing defaults
to 1.3 meters and cannot be less than the crown diameter. Impossible counts
fail before publication. Heightfields cannot represent caves or overhangs.

Every generated base and LOD asset uses the shared `scene3d_materials` canonical
OBJ projection: one named `surface`, with no invented source material index or
Blender local slot index. Adding this projection creates a new immutable asset
identity even when its OBJ bytes match an earlier generated asset. Existing
projects and their old pins remain reopenable during regeneration upgrades.
The projection records logical slot metadata. The Blender inspection demo
assigns its own clay materials.

Generated assets and recipes have exact file hashes. Generated nodes retain
fingerprints and stable IDs. Regeneration preserves changed nodes, manual
children where valid, and deleted-node tombstones, and returns explicit
conflicts. `policy='reject'` refuses any changed/deleted generated node.
Other generators' recipe records and authored nodes are retained. A changed
parenting dependency that makes regeneration invalid fails atomically under
the existing graph/snapshot validation.

`load_meshes(root, scene_path)` returns verified generated geometry keyed by
node ID as `{vertices, triangles}` in local coordinates. It accepts only the
bounded triangular OBJ grammar owned here. Imported GLB/rig geometry continues
to use the import/evaluation adapter.

Run focused regression coverage with:

```bash
PYTHONPATH=scripts:tests python -m unittest test_rig_scene3d_environment test_rig_scene3d_math -v
```

`demonstrate_scene3d_environment.py DESTINATION --blender /path/to/blender`
constructs a workshop, exports its real geometry to GLB, independently reimports
that GLB, and renders an inspection PNG. The inspection image explicitly hides
ceilings; the exported GLB retains them. In shared coordinated runs this command
must hold the native validation flock for its entire execution. Saved receipts
report actual runtime versions and exact hashes.

Remaining issue #61 acceptance: full architectural/themed catalogs, material
assignment and terrain material blending through the lookdev owner, runtime
LOD selection policies and richer layout policies still need implementation
and review. Neither these APIs nor the example claim whole-issue completion.
