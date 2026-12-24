# Volumetric VFX contracts

Four strict, versioned records describe procedural clouds, god-ray rigs, particle splashes
and compositor effects. This foundation only validates them. It does not synthesize a
volume, surface particles, render or change an image.

```sh
python scripts/vfx_volumetrics.py capabilities
python scripts/vfx_volumetrics.py validate --file examples/vfx-volumetrics/cumulus.json
python scripts/vfx_volumetrics.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the limits and the planned
operations, all with `available: false`.

`validate` needs Pillow and `requirements-rig.txt`. It checks one record, then the size and
SHA-256 of every file the record declares. Paths are relative to `--root`, which defaults to
the record's folder. It does not read point values, decode an image or validate a referenced
light, so it reports `payload_contents_inspected: false`. Failures print a JSON error to
stderr and exit with status 2. An error names the place in the record. It never repeats a
rejected value, an unknown field name or a local path.

Definitions live in `scripts/vfx_volumetrics_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Every field is
required except `extensions`, a list of namespaced payload files as in the Model3D records.
A part that does not apply is null. Whole numbers must be written without a decimal point.

Coordinates are right-handed with +Y up, in meters. Colors are scene-linear sRGB. Frame rates
are rational, within 0.001 to 1000.

## Shared parts

A `grid` has 1 to 4096 `cells` along X, Y and Z, and `bounds_m`. Values belong to cell
centers. The outermost `border_cells` on each side stay exactly zero, so a cloud never
touches its box and a surface always closes. `vfx_volumetrics_contracts.cell_size_m` returns
the cell size, which must be at least one micrometer.

A `medium` has:

| Field | Meaning |
| --- | --- |
| `extinction_per_m` | Light lost per meter. A uniform medium passes `exp(-extinction_per_m x distance)`. |
| `scattering_albedo` | Share of that loss that is scattered rather than absorbed, per color channel, 0 to 1. |
| `anisotropy` | Henyey-Greenstein `g`, -0.95 (backward) to 0.95 (forward). |

In Blender 4.5 these are the `Density`, `Color` and `Anisotropy` inputs of Principled Volume,
with `Absorption Color` left black.

`limits` caps one run. No value may exceed the ceiling that `capabilities` prints. A grid
needs four bytes per cell within `memory_bytes`, and no more cells than `voxels`.

## `volume-cloud-field`

A seeded density field, static or animated. The density of a cell is `extinction_per_m`
times the noise times the falloff.

- `noise`: `worley_weight` mixes Worley (1) with Perlin (0) noise. Each of the `octaves`
  doubles `frequency_per_m` and multiplies the amplitude by `gain`. `coverage` is the share
  of the noise range that holds cloud: 1 keeps all of it, lower values open gaps.
- `falloff`: `bottom_fade` and `top_fade` are the shares of the height over which density
  rises from zero at the bottom and drops to zero at the top. `side_fade` is the same share of
  the horizontal radius. Zero means no fade.
- `animation`: null for a still field. Otherwise the frame rate, frame count, drift in
  `wind_m_per_s`, and `evolution_hz`, how fast the pattern itself changes.

All frames together, at four bytes per cell, must fit `limits.cache_bytes`.

## `volume-god-ray-rig`

- `domain`: the box that holds the fog and its uniform `medium`. It is required, because fog
  on Blender's `World Output.Volume` also blocks the sky and sun behind the scene.
- `light`: a [LookDev](lookdev-contracts.md) `light3d` record, which owns the light's type,
  position, direction and intensity.
- `gobo`: null, or a flat shadow blocker. Its local X and Y axes carry `size_m`, turned by
  the unit quaternion `rotation_xyzw` and centered on `center_m`. Its pattern is an `image`,
  where white passes light, or a `procedural` one: `leaves`, `slats` or `ripples`, with a
  seed, `openness` (the share that passes light) and `feature_size_m`.
- `cycles`: the Blender scene settings of the same names. The ceilings are 1024 volume steps
  and 16 volume bounces.

The record holds no camera, so it cannot tell whether the gobo is in view.

## `particle-splash-cache`

One entry in `frames` per frame, counted from `start_frame`. Each gives its number of
`particles` and a `points` file, which is null when there are none. The file holds one row of
little-endian 32-bit floats per particle, without a header:

| `point_layout` | Row |
| --- | --- |
| `position-radius` | x, y, z, radius, in meters |
| `position-radius-velocity` | the same, then the velocity along x, y and z in meters per second |

`surface` is null for a points-only cache. Otherwise it describes one marching-cubes grid for
all frames. A particle that reaches outside the grid's border must be refused, not cropped.

- Each particle adds a field that is 1 at its center and 0 at `influence_radius` times its
  own radius. The surface is where the sum equals `iso_level`, between 0 and 1, so even a
  lone particle has a surface.
- `max_stretch` is the greatest ratio between a droplet's longest and shortest axis. 1 keeps
  every droplet round.

`velocity_export` is `none`, `points`, or `vertices` for velocity on the meshed surface.
The last two need a layout with velocity, and `vertices` needs a `surface`.

## `vfx-compositor-fx`

Effects on a scene-linear image with a depth pass in meters from the camera. At least one is
not null. They apply in this order, because haze lies in front of lit surfaces and hot air
bends everything behind it:

1. `caustics`: light patterns projected along Y. `scale_m` is the size of one cell in the scene.
2. `aerial_haze`: `extinction_per_m` holds at and below `base_height_m`, and shrinks by
   `exp(-height_falloff_per_m x height)` above it. Haze adds `scatter_rgb` as it hides the
   surface.
3. `heat_haze`: shifts pixels by up to `amplitude_px`. `frequency_per_px` is the coarsest
   pattern, and each octave doubles it. Both are in pixels of the processed image, so a
   half-size preview needs half the amplitude and twice the frequency. `depth_range_m` limits
   the effect to surfaces between two depths, or is null.

Lens effects such as bloom, glare and grain belong to the
[cinematic contracts](cinematics3d-contracts.md).

A valid record is a consistent request. It does not prove that anything was generated or
rendered, or how it looks.
