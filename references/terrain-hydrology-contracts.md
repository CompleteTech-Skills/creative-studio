# Terrain, hydrology and biome contracts

Three strict, versioned records describe how water shapes a heightfield, where it flows and
what then covers the ground. This foundation only validates them. It erodes no terrain,
routes no water and paints no map.

```sh
python scripts/terrain_hydrology.py capabilities
python scripts/terrain_hydrology.py validate --file examples/terrain-hydrology/erosion.json
```

`capabilities` needs only the Python standard library. It lists the records, axes, channels
and limits below. `validate` needs `requirements-rig.txt`, but not NumPy or Pillow. Failures
print a JSON error to stderr and exit with status 2. An error names the place in the record,
such as `/rules/0/weights`, and never repeats a rejected text, an unknown field name or a
local path.

| Kind | Contents | Example |
| --- | --- | --- |
| `terrain-erosion-spec` | Droplet erosion, then slippage of slopes that are too steep | `examples/terrain-hydrology/erosion.json` |
| `hydrology-watershed-spec` | Filled pits, flow, streams | `examples/terrain-hydrology/watershed.json` |
| `biome-splat-profile` | Rules that turn elevation, slope, direction and moisture into ground channels | `examples/terrain-hydrology/biomes.json` |

Definitions live in `scripts/terrain_hydrology_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Each field's meaning
is in its schema. Every field is required, and a part that does not apply is null. Whole
numbers must be written without a decimal point. Field names end in their unit: `_m` meters,
`_deg` degrees. Version 1 can grow only by optional fields, whose absence means "not stated".

## Grid and compass

The grid is that of `scene3d_terrain.Heightfield`: `heights[row, column]` holds meters along
+Y. Columns run along +X and rows along +Z, with samples on all four edges. `cell_size_m(grid)`
returns the distance between neighboring samples, which may differ along X and Z:
`width_m / (columns - 1)` and `depth_m / (rows - 1)`.

A side has 2 to 2048 samples. `Heightfield` itself takes only square grids of up to 257
samples and 10,000 meters a side, so a larger grid must be reduced or split before it becomes
a Scene3D mesh.

East is +X and north is **-Z**, so row 0 is the northern edge and a map drawn row by row has
north at the top. The direction of a slope is the compass direction it faces, which is
downhill, counted clockwise from north. For height `h` it is `atan2(-dh/dx, dh/dz)`.

`D8_NEIGHBORS` lists the eight neighbors as (column, row) steps, clockwise from east. Slopes
between samples use the real horizontal distance, so diagonals are longer.

## `terrain-erosion-spec`

`droplet_count` droplets fall at random places. Each starts with one unit of water, no
sediment and speed 1, and moves by one sample spacing in each step:

- Its new direction is `inertia` times the old one plus `1 - inertia` times the steepest way
  down, both as unit vectors.
- It can carry `sediment_capacity * fall * speed * water`, where `fall` is what it descended
  in this step in meters. Sediment counts in meters of height on one sample.
- Below that capacity it picks up `erode_speed` times the difference, but never digs deeper
  than its fall. Above it, it drops `deposit_speed` times the difference. Going uphill, it
  fills the hollow behind it first.
- It then loses the share `evaporation` of its water. It stops at the grid edge, or after
  `max_steps_per_droplet` steps.

After the droplets, material slips down wherever the slope to one of the eight neighbors
exceeds `tan(talus_angle_deg)`. Slippage ends when no such slope is left, or after
`max_thermal_iterations` passes. A solver that reaches that limit must report slopes that are
still too steep. Relaxing only neighbors is slow: a trial on the example's 256 x 256 grid
took about 19,000 passes.

`Heightfield(max_slope=...)` measures whole triangles. Their slope combines two neighbors and
can reach `sqrt(2) * tan(talus_angle_deg)`, so giving it the talus angle would flatten a
finished terrain again.

All droplets together may take at most 268,435,456 steps: one droplet for each sample of the
largest grid, for 64 steps. Slippage has no such combined limit, so a solver needs its own.

The record does not state the random generator, how speed grows with the fall, the capacity
on level ground or how far around a droplet the ground is worn. A solver documents its
choices. The same seed gives the same terrain only with the same solver version.

## `hydrology-watershed-spec`

- Water leaves the grid at every edge sample. Every other sample drains to the neighbor with
  the steepest fall per meter. Among equals, the first in `D8_NEIGHBORS` receives it.
- A pit is filled up to the lowest point of its rim. That level surface minus the ground is
  the lake depth.
- For routing, each filled sample must also lie at least `pit_fill_tolerance_m` above the
  next one on its way out. This small tilt is not lake depth. It adds up along the way, so
  keep it small. Use `float64`: in `float32` such small falls round away.
- Accumulation counts samples, itself included, so all edge samples together count the whole
  grid. A sample belongs to a stream when its count is at least `min_accumulation_cells`.
- `export_strahler_order` asks for the Strahler order within those streams: 1 at a source,
  and one more where two streams of the same, highest order meet.

The threshold is a number of samples. The same terrain at another resolution needs another
threshold, so the record names its grid.

## `biome-splat-profile`

A profile has no grid and can be used for many terrains. Its channels, in splat map order,
are `rock` (R), `alpine_snow` (G), `forest` (B), `meadow` (A) and `riparian_sand`, the extra
channel.

Every rule has up to four conditions and one weight for each channel. The weights must add up
to 1, within 0.000005 for rounded numbers. So must `default_weights`. Divide by the actual
sum before use.

A condition has full effect from `minimum` to `maximum`. Over the distance `falloff` outside
each end the effect fades along `3t^2 - 2t^3`, where `t` runs from 1 at the end to 0. Null
leaves an end open. Elevations are absolute heights in meters. `aspect` works the same way
around its center, on both sides.

The effect `e` of a rule is the product of its conditions. With `E` as the sum over all rules,
the ground at a sample is

```text
(sum of e * weights + max(0, 1 - E) * default_weights) / max(1, E)
```

This adds up to 1 everywhere and needs no special case where no rule applies. It has no jumps
unless a `falloff` is 0.

Level ground faces no direction. A rule with an `aspect` therefore needs a `slope_deg`
minimum above 0 and a falloff that is not larger, so its effect is 0 there.

Moisture runs from 0 to 1. It is the larger of two values:

- `1 - d / water_reach_m`, but not below 0, where `d` is the distance to the nearest sample
  of a stream or lake
- if `wetness_index` is given, `(TWI - dry) / (wet - dry)`, limited to 0 to 1. The topographic
  wetness index `TWI` is `ln(a / tan(slope))`, where `a` is the drained area divided by the
  square root of one cell's area, and `tan(slope)` counts as at least 0.001.

`moisture_source` may be null only if no rule uses moisture.

A valid record is a consistent request. It does not prove that a terrain was made or that it
looks natural.
