# Roads, footpaths and stream beds on terrain

`scripts/world_spline_carve.py` carves one smooth path into a Scene3D heightfield
and builds the road or stream surface that lies on it. It needs NumPy, which
`requirements-rig.txt` pins, and is a Python API without a command.

```python
from scene3d_terrain import Heightfield
from world_spline_carve import carve

hills = Heightfield(width=20, depth=20, resolution=65, seed=3, elevation=2)
road = carve(hills, [[-9, -6], [-3, -2], [2, 4], [9, 5]], half_width=1, falloff=2)
ground = road.terrain.mesh()     # the carved terrain; hills itself is unchanged
surface = road.ribbon.obj()      # the UV-mapped ribbon as OBJ bytes
```

To put the carved ground into a scene, pass `road.terrain.heights.tolist()` as the
`heights` of a `terrain` recipe with the same width, depth, resolution and
elevation bound; see [generated environments](scene3d-environment.md). The ribbon
is a separate OBJ mesh in the same coordinates. No recipe publishes it yet: import
it like any other model. Carve several paths by passing the result's terrain to the
next call. Where they overlap, the later path wins and the earlier ribbon no longer
fits, so keep their corridors apart.

## Inputs

Everything is in meters, right-handed Y-up, on the terrain's own grid.

- `points`: 2 to 256 `[x, z]` control points. The centerline is a centripetal
  Catmull-Rom spline through all of them, so uneven spacing makes no loops.
- `elevations`: one path height per point, on the same spline. The default is the
  ground height at each point. A stream needs values below the ground.
- `half_width`: the bed is level across up to this distance from the centerline.
- `falloff`: beyond the bed, the ground returns to its old height over this distance.
- `lift`: how far the ribbon lies above the bed, 0.0005 by default and at most 0.001.

## What the result guarantees

- With `d` the distance to the centerline, the ground is `path + (old - path) * s`,
  where `s = t * t * (3 - 2 * t)` and `t = (d - half_width) / falloff`, held within
  0 and 1. Height and slope are continuous at both edges of the bank. Past either end
  of the path, the bed is rounded and keeps its grade. Samples farther away than
  `half_width + falloff` keep their exact old values.
- The ribbon is cut along the terrain's own triangles. Its height is the carved
  ground plus `lift` at every point, not only at its corners, so it cannot float or
  clip at any resolution. All its triangles face up. Where the path meets the
  terrain's edge, the ribbon ends exactly there.
- U runs from 0 on the left to 1 on the right of the direction of travel. V grows
  forward by 1 for every full ribbon width.
- Nothing is random: the same input gives the same result.

`centerline` holds `[x, y, z]` samples of the designed spline and `length_m` its
horizontal length. A grid cannot follow every spline exactly: `profile_error_m` is
the largest gap between the carved ground and the designed height. Raise the
terrain resolution if it is too large. The ribbon fits the ground either way.

## What is refused

Every refusal is a `RigError`, and nothing is changed.

- A `half_width` or `falloff` shorter than one terrain cell diagonal. The grid could
  not hold a level bed or a bank.
- A path that bends, crosses or returns so closely that `half_width + falloff`
  overlaps itself. The error names a sum that fits. Crossings need separate paths
  and a junction or bridge, which this module does not build.
- A path that leaves the terrain, at a point or in a curve between points.
- A result above the terrain's elevation bound, or steeper than its `max_slope`.
- A path that needs more than 4,096 ribbon sections or 200,000 ribbon triangles.

Exports with 32-bit positions can only place points about 0.0005 meters apart beyond
4,096 meters from the origin, so out there the ribbon can touch the ground.

Erosion, water surfaces and vehicle-ready road profiles are out of scope.

## Tests

```bash
python -m unittest discover -s tests -p 'test_rig_world_spline_carve.py' -v
```

The `interoperability` gate runs the same file.
