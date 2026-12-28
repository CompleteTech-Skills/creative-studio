# Tree, leaf, vine and wind contracts

Four strict, versioned records describe a plant: how it branches, what its leaves look like, how a
vine climbs a surface and how the wind moves it all in a loop. This foundation only validates them.
It grows no plant, paints no leaf and animates nothing.

```sh
python scripts/botany.py capabilities
python scripts/botany.py validate --file examples/botany/tree.json
python scripts/botany.py validate --file examples/botany/vine.json --root examples/botany
```

`capabilities` needs only the Python standard library. It lists the records, presets, axes and
limits. `validate` needs `requirements-rig.txt`, but not NumPy or Pillow. The local `--file` path
can be a symbolic link to a regular file. An unreadable record returns `BOTANY_IO` and a record
over 1 MiB returns `RIG_LIMIT_JSON`.

Files named inside the record must use portable paths without symbolic links. Their paths start
at `--root`, which defaults to the folder containing the supplied `--file` path, even for a link.
Validation checks each file's size and SHA-256. Failures print a JSON error to stderr and exit with status 2. An
error names the place in the record, such as `/roots_m/1`, and never repeats a rejected text, an
unknown field name or a local path.

| Kind | Contents | Example |
| --- | --- | --- |
| `botany-tree-spec` | Growth, branch thickness and bark of a tree or shrub | `examples/botany/tree.json` |
| `botany-leaf-spec` | One leaf, its textures and the crown it fills | `examples/botany/leaf.json` |
| `botany-vine-spec` | A vine on a mesh, a collider or a surface from the caller | `examples/botany/vine.json` |
| `botany-wind-spec` | A looping wind for any of these plants | `examples/botany/wind.json` |

Definitions live in `scripts/botany_contracts.py`. `python scripts/generate_schemas.py` writes the
matching files in `profiles/`, and CI runs it with `--check`. Each field's meaning is in its schema.

### Standalone tree and wind inputs

The validator also accepts the original standalone version 1 records under the same tree and
wind kinds. The presence of `units` selects this format. Both schemas reject mixed records.

- A standalone tree uses `units` of `"m"`, `depth`, `stem_radius_m` and a phyllotaxis name.
- A standalone wind uses `units` of `"s"`, up to 64 `harmonics` with `phase` in radians, and
  `phase_weights`. The horizontal `direction` must have length 1 within 0.000001.

Standalone inputs accept integral decimals such as `12.0` for counts. They have no `id`,
`version` or `extensions`. Successful validation returns `ok`, `schema_version` and `kind`.
The top level of `capabilities` describes these standalone records. For example,
`limits.harmonics` is 64 and `phyllotaxis` lists the mode names.

### Plant documents

The examples and the rest of this guide describe the format with `id` and `version`.
See `plant` in the capabilities output for all four kinds, their limits and the angles for
each mode. In particular, `plant.limits.harmonics` allows 16 gusts per wind record.
Every field is required except `extensions`, and a part that does not apply is null. Write integer
fields without a decimal point or exponent. Field suffixes give units in meters (`_m`), degrees
(`_deg`) or seconds (`_s`). Directions must have length 1 within 0.00001, so write six decimals.

For comparisons between tree and vine dimensions, the validator uses the decimal values
as written. Use at most 512 decimal places after applying any exponent to nonzero heights,
radii, root coordinates, standoff and spacing.

Version 1 can grow only by optional fields, whose absence means "not stated". A field that needs
another axis or reference says so itself.

## Axes and seeds

Plants use the canonical 3D axes: +Y is up, gravity points along -Y, the ground is at y = 0, and a
tree stands on the origin. A leaf lies with its base at its own origin, its midrib along +Y, its
width along X and its upper side toward +Z.

`seed` is the only source of randomness, and each record has its own. The same record gives the
same plant only with the same version of a solver. For equal results on every platform, draw
random numbers in a fixed order from `random.Random(seed).random()`, and round positions before
comparing or hashing them: the last digit of a sine or cosine can differ between platforms.

## Limits on growth

Growth rules can multiply without end: three shoots at each fork are 531,441 after 12 rounds. So
the records limit the result, and a solver must stop while it grows, not count afterwards.

- `recursion_depth` is at most 12 and `max_segments` at most 25,000. Grow round by round, all
  branches of a round before the next, so that the limit thins the whole crown and not one side.
- `max_nodes` ends a vine after at most 25,000 points.
- Stems may need at most 500,000 vertices, counted as `2 * (sides + 1)` for every segment or
  point. With 25,000 segments that leaves at most 9 sides. Caps are not counted.
- A crown has at most 250,000 triangles at full detail, and no simplified crown may allow more
  than the one before it.

Validation checks these limits separately. Before export the solver must count vertices and
triangles for stems, caps and all crown LODs together against the Model3D limits. For example,
125,000 full-detail quads and 125,000 cards with four vertices each already use all 1,000,000
vertices. Reduce detail or refuse export if the combined meshes exceed a limit.

When twigs request more than `max_leaves`, thin the crown evenly.
No record limits the time of a solver.

## `botany-tree-spec`

`preset` selects the growth rules, which belong to the solver. The numbers mean the same for every
preset:

- **Height:** the finished skeleton is scaled as a whole until its highest point is at `height_m`.
  Radii are not scaled. They are given in meters.
- **Thickness:** at every fork `radius_parent^n >= sum of radius_child^n`, where `n` is
  `radius_exponent`. With `c` shoots and an `apical_dominance` of `d`, the leading shoot gets the
  share `d + (1 - d) / c` of `radius_parent^n`, and each other shoot gets `(1 - d) / c`.
- **Pruning:** a shoot thinner than `min_twig_radius_m` does not grow. A tree therefore has at most
  `(trunk_radius_m / min_twig_radius_m)^n` twigs, whatever its depth. The thinnest twig must be at
  least 0.00001 of the height, or it would lose its shape in the 32-bit coordinates of glTF.
- **Direction:** a growing branch bends toward the pull
  `gravitropism * [0, -1, 0] + phototropism * light_direction`. Positive gravitropism pulls down.
  The two can cancel each other, and then nothing bends the branch. How fast it bends is up to the
  solver.
- **Bark:** `bark_tile_m` is the length of branch that one repeat of the texture covers. Around a
  branch, a texture repeats a whole number of times.

`phyllotaxis` arranges the buds around a stem, and the leaves too, because buds grow where leaves
are attached:

| Mode | At each node | Turn to the next node |
| --- | --- | --- |
| `alternate` | 1 | 180 degrees |
| `opposite` | 2 | 90 degrees |
| `whorled` | `whorl_size`, 3 to 12 | half the angle between two of them |
| `fibonacci` | 1 | 137.50776405003785 degrees |

`phyllotaxis_angles_deg(phyllotaxis, node)` returns the angles for one node. `whorl_size` is null
for the other modes. Positive angles are right-handed about the direction of growth. Zero starts
at +Z on the upright (+Y) trunk. Carry zero through each bend and onto each side shoot by the
shortest rotation from the parent growth direction to the new one. Collinear shoots keep the
same zero. For a reversal, turn 180 degrees about that zero direction.

## `botany-leaf-spec`

- `length_m` and `width_m` are measured along the surface, so bending changes neither. The midrib
  turns by `midrib_droop_deg` from the base to the tip, along a circular arc and toward the lower
  side. Each half of the blade turns by `lateral_camber_deg` from the midrib to its edge, along a
  circular arc and toward the upper side. Negative values bend the other way.
- `primary_veins` counts the main veins from the base: one in each lobe of a palmate blade, which
  has at least three, and one in each needle of a cluster. A fern frond has exactly one.
- `secondary_vein_pairs` counts the side veins on each side of a main vein. In a fern frond each is
  the midrib of a leaflet, so there is at least one pair. Needles have none.
- The textures are square whatever the shape of the leaf. Colors are sRGB.
- For a needle cluster, the sizes are those of the whole cluster. The width of one needle is up to
  the solver.
- `leaves_per_twig` leaves grow on the last segment of each branch. Their nodes follow the
  phyllotaxis of the tree record. A vine places its leaves with `leaf_probability` instead.
- Before bending the blade, let `a` be the unit direction of twig growth and `r` the outward radial
  unit vector perpendicular to it at the leaf's phyllotaxis angle. With `t = twig_angle_deg` in
  degrees, the base midrib is `cos(t) a + sin(t) r` and the upper normal is `sin(t) a - cos(t) r`.
  This fixes the roll even at 0 and 180 degrees. On a vine the upper side faces away from the
  climbing surface.
- `lod1_max_cards` and `lod2_max_cards` limit the flat cards of the simplified crowns.

## `botany-vine-spec`

`target` names the surface: a GLB or OBJ file, or one collider of a physics world document. Its
coordinates are those of the vine. The record does not cover further files that the target refers
to. A null `target` means that the caller supplies the surface, such as a Scene3D heightfield.
Validation does not open the mesh, so it cannot tell whether a root is near the surface.

Validation checks that the input points in `roots_m` are at least `stem_spacing_m` apart.
The solver must recheck `stem_spacing_m` after projecting the roots onto the nearest points on
the surface. Refuse roots that land too close together, including coincident projections.

`standoff_m` is the distance from the surface to the middle of a stem. It is at least
`stem_radius_m`, so that no stem cuts into the wall, and `stem_spacing_m` is at least twice that
radius. `phototropism` pulls stems toward the light along the surface: 1 leads straight there, 0
lets them wander. At a fork, stems may be closer than `stem_spacing_m` until they have parted.

`tendril_curl_ratio` is the share of a tendril, from its tip, that is coiled. Null means no
tendrils.

Coordinates may reach 1000 meters. Far from the origin, 32-bit coordinates are too coarse for a
thin stem, so keep the target near it.

## `botany-wind-spec`

The gust shares must sum to 1 within 0.00001. Divide each share by the actual sum before
weighting its sine wave. With `u = t / loop_period_s`, this keeps `g` between -1 and 1.

```text
weight = share / sum(shares)
g(u) = sum of weight * sin(2 pi * (harmonic * u + phase_deg / 360))
```

Every harmonic is a whole number of cycles in the loop and may appear once. For key indices
`i` from 0 through `keys_per_loop`, wrap the index before subtracting any offset. Use
`u = (i % keys_per_loop) / keys_per_loop`. For example, with `offset = 0.1` and harmonic 7,
both endpoints evaluate `7 * (0 - 0.1)`. This makes the last key equal the first even in
floating-point arithmetic.

For `direction_xz = [dx, dz]`, all layers turn right-handed about the normalized axis
`[dz, 0, -dx]`. A positive angle turns +Y downwind. Each layer's angle in degrees is

```text
sway_deg * (steady_share + (1 - steady_share) * g(u - offset))
```

With `steady_share` of 0.5 or more the angle is always nonnegative. Each offset contribution
is the layer's `phase_weight` times a random number from 0 to 1, drawn once per moving part.

- **Trunk.** Use one offset per tree, zero for a single tree. At rest height `y` above ground,
  rotate the trunk tangent by `h` times the trunk angle, where `h = y / max_trunk_y` and
  `max_trunk_y` is the highest point of the resting trunk. Integrate the rotated tangents
  along the trunk from its fixed base, preserving length. An upright trunk becomes an arc.
- **Branch.** Apply branch sway and phase once per branch leaving the trunk. Add its offset
  contribution to the trunk offset. Carry the branch with the trunk at its attachment and
  rotate it as one piece about that joint by the branch angle. All descendants inherit both
  the turn and offset. Nested forks add neither.
- **Leaf.** Add one leaf contribution to its support's offset and rotate the blade about its
  base relative to that moving support. Vines use only the leaf layer. Their stems stay at
  `standoff_m` and the support offset is zero.

`keys_per_loop` is the number of equal time steps, so an animation has one key more. The fastest
gust needs at least 8 keys in each cycle; straight lines between them then miss the curve by at
most 8 percent.

A valid record is a consistent request. It does not prove that a plant was made or that it looks
natural.
