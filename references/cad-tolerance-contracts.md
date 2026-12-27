# CAD tolerance contracts

Two strict, versioned records describe how far a made part may differ from its CAD model: the
geometric tolerances of one part with their datums, and a chain of dimensions that leaves a gap
in an assembly. This foundation only validates them. It measures no part, calculates no
stack-up, moves no mesh and draws no callout.

```sh
python scripts/cad_tolerance.py capabilities
python scripts/cad_tolerance.py validate --file examples/cad-tolerance/housing.json
python scripts/cad_tolerance.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and
limits below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy or a CAD tool. It checks one record, then
the size and SHA-256 of every file the record declares. Paths start from `--root`, which
defaults to the record's folder. Links are refused. Failures print a JSON error to stderr and
exit with status 2. An error names the place in the record. It never repeats a rejected text,
an unknown field name or a local path.

## Records

Definitions live in `scripts/cad_tolerance_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Examples in `examples/cad-tolerance/` |
| --- | --- | --- |
| `gdt-feature-spec` | Planes, holes and shafts of one part, their datum letters, size limits and tolerances | `housing.json`, `shaft.json` |
| `tolerance-stackup-spec` | The dimensions that add up to a gap, its limits and the settings of a simulation | `stackup.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. A part that does not apply is null, or an empty list. A missing field is an
  error, never a default.
- Whole numbers must be written without a decimal point.
- All lengths are in meters, and field names say so with `_m`. A drawing in millimeters has to be
  converted first: 0.1 mm is `0.0001`, and 5 um is `0.000005`. A tolerance above `0.1` is refused,
  but `0.05` is accepted and means 50 mm.
- Coordinates are canonical: +X right, +Y up, +Z forward, right-handed. They are the coordinates
  of the CAD model of the part, or of the assembly for a stack-up.
- A direction is a vector of length 1, within 0.00001. Two directions count as parallel or square
  within the same 0.00001 (0.00057 degrees). Write every decimal: with six of them, an axis can
  be off by about 0.1 um over 100 mm. A consumer divides each direction by its length first.
- `conventions` repeats these choices. A record with a different block is refused, so convert first.

Version 1 can grow only by optional fields and by further names in a list of choices, so that
existing records stay valid. The absence of such a field means "not stated". Anything else needs
a new `schema_version`.

## `gdt-feature-spec`

`part_id` names the part, with the same ID as in a Model3D or OpenCAD record. Each entry of
`features` has an `id`, a `datum_label` or null, a `geometry` and a list of `control_frames`.

### Geometry

| `type` | Fields |
| --- | --- |
| `plane` | `origin_m` is any point of it. `normal` points out of the material |
| `cylindrical_face` | `surface` is `hole` or `shaft`. `origin_m` is the middle of one end, and `axis` points from there to the other end, `length_m` away. `diameter` has `nominal_m`, `minimum_m` and `maximum_m` |

`nominal_m` is the diameter in the CAD model. It may lie outside the limits: the seat in
`shaft.json` is modeled with 8 mm and made with 7.986 to 7.995 mm.

A measured surface is a set of points, such as the vertices of a mesh. The flat facets between
them do not count. It has two sizes:

- the **inner diameter**, of the largest cylinder that the points surround, with none inside it,
- the **outer diameter**, of the smallest cylinder around the points, with none outside it.

Each of these cylinders may move and tilt freely. The size passes when the inner diameter is at
least `minimum_m` and the outer diameter at most `maximum_m`, for a hole and for a shaft. Both
limits themselves pass.

The **measured axis** is that of the cylinder fitted to the points by least squares.

### Control frames

| Field | Meaning |
| --- | --- |
| `characteristic` | What is controlled, see the next table |
| `zone` | `diametral`, `bilateral` or `unilateral` |
| `tolerance_m` | Diameter of a diametral zone, full width of any other one, 0 to 0.1 |
| `unilateral_side` | `adds_material` or `removes_material` for a unilateral zone, otherwise null |
| `material_modifier` | `MMC`, `LMC` or `RFS`. `RFS` has to be written out |
| `datums` | Up to three letters: primary, secondary, tertiary |

| `characteristic` | On a `plane` | On a `cylindrical_face` | `material_modifier` | `datums` |
| --- | --- | --- | --- | --- |
| `flatness` | `bilateral` | - | `RFS` | none |
| `perpendicularity`, `parallelism` | `bilateral` | `diametral` | any | 1 to 3 |
| `concentricity` | - | `diametral` | `RFS` | 1 to 3, one with the same axis |
| `true_position` | - | `diametral` | any | 1 to 3 |
| `profile_surface` | `bilateral`, `unilateral` | `bilateral`, `unilateral` | `RFS` | 1 to 3 |

On a plane the modifier is always `RFS`, because a plane has no size. Any other combination is
refused. A feature can have several frames, but not two with the same characteristic and the same
datums. Every frame is judged alone, and each feature too: the record cannot say that a pattern
of holes may move together.

A tolerance below 0 is refused. A tolerance of 0 needs `MMC` or `LMC` and a range of sizes,
because otherwise no real part could pass.

### Measured value of each characteristic

A frame passes when the measured value is at most the allowed value, which is `tolerance_m` for
`RFS`. The true direction and place of a feature are the nominal ones, carried over with the
datum frame (see below).

| Characteristic | Measured value | Example |
| --- | --- | --- |
| `flatness` | Least distance between two parallel planes, in any direction, with all points between them | Points from 0.01 mm below to 0.02 mm above such a middle plane: 0.03 mm |
| `parallelism`, `perpendicularity` of a plane | The same, but the two planes keep the true direction | A face parallel to datum plane A, with points 19.98 to 20.01 mm from A: 0.03 mm |
| `parallelism`, `perpendicularity` of an axis | `length_m` times the tangent of the angle between the measured axis and the true direction | 20 mm long and tilted by 0.005 radians: 0.1 mm |
| `true_position`, `concentricity` | Twice the distance from the measured axis to the true axis, at the worse of the two ends | Off by 0.03 mm along one side and 0.04 mm along the other, at both ends: 0.1 mm |
| `profile_surface` | See the next paragraph | |

- The ends are the two planes square to the true axis at `origin_m` and at the other end. The
  distance is taken within these planes.
- The zone of `parallelism` and `perpendicularity` has a direction but no place. A hole that is
  square to A in the wrong spot has a perpendicularity of 0. A round zone may move until the tilted
  axis just fits, so its value is the drift of the axis over the length, not twice that.
- When the datums of a plane leave a turn open, the two planes take the turn that gives the least
  value. A face that is perpendicular to A alone may be turned about the normal of A by any angle.
- `concentricity` compares axes. It is the same as `true_position` for a feature on the axis of a
  datum.
- A tool that finds the direction of two flat planes by least squares reports the same value or a
  larger one. It may refuse a good part, but does not pass a bad one.

For `profile_surface`, `d` is the distance of a point from the true surface, above 0 where the
part has too much material. The true surface is the plane, or the cylinder with `nominal_m` around
the true axis. So `d` is above 0 inside a hole that is too narrow.

| `zone` | Passes when | With 0.3 mm and points from -0.1 to 0.04 mm |
| --- | --- | --- |
| `bilateral` | every `d` is from `-tolerance_m / 2` to `tolerance_m / 2` | passes, since the limits are -0.15 and 0.15 mm |
| `unilateral`, `adds_material` | every `d` is from 0 to `tolerance_m` | fails at -0.1 mm |
| `unilateral`, `removes_material` | every `d` is from `-tolerance_m` to 0 | fails at 0.04 mm |

The size limits of a cylinder still apply beside its profile.

### MMC and LMC

With `MMC` or `LMC`, the allowed value is `tolerance_m` plus a bonus. The bonus is 0 at the size
with the most material (`MMC`) or the least material (`LMC`), and grows as the size moves away
from it. A part whose size fails has no bonus and fails.

| | Hole: bonus | Hole: boundary | Shaft: bonus | Shaft: boundary |
| --- | --- | --- | --- | --- |
| `MMC` | inner diameter - `minimum_m` | `minimum_m` - `tolerance_m` | `maximum_m` - outer diameter | `maximum_m` + `tolerance_m` |
| `LMC` | `maximum_m` - outer diameter | `maximum_m` + `tolerance_m` | inner diameter - `minimum_m` | `minimum_m` - `tolerance_m` |

The boundary is the virtual condition: the diameter of a perfect cylinder at the true place, or
only in the true direction for `parallelism` and `perpendicularity`. With `MMC` the material stays
on its own side of it, which leaves room for a mating part. With `LMC` it always lies within the
material. `virtual_condition_m(geometry, control_frame)` returns it, or None for `RFS`. A boundary
of 0 or less is refused. The allowed value decides whether a part passes. The boundary serves
callouts and clearances.

Four examples, in millimeters, with all diameters of the measured part equal:

| | Limits | `tolerance_m` | Measured size | Bonus | Allowed | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Hole, `MMC` | 4.5 to 4.7 | 0.2 | 4.6 | 0.1 | 0.3 | 4.3 |
| Hole, `LMC` | 4.5 to 4.7 | 0.2 | 4.63 | 0.07 | 0.27 | 4.9 |
| Shaft, `MMC` | 7.9 to 8 | 0.05 | 7.96 | 0.04 | 0.09 | 8.05 |
| Shaft, `LMC` | 7.9 to 8 | 0.05 | 7.96 | 0.06 | 0.11 | 7.85 |

If the axis of the first hole is 0.12 mm away from its true place, its true position is 0.24 mm.
It passes with `MMC` and fails with `RFS`.

Datums have no modifier. A hole or shaft that is a datum counts with its axis, whatever its size.

### Datums

`datum_label` makes a feature a datum. The letters are A to Z without I, O and Q, which look like
1 and 0. Each letter is used once in a record, and the order of the alphabet means nothing: only
the order in `datums` counts.

A frame is refused when

- it names a letter twice, or one that no feature has,
- it is a `flatness` frame with a datum, or any other frame without one,
- one of its datums depends on the feature itself, directly or through the frames of other datums,
- two of its datums are neither parallel nor square to each other in the nominal part,
- a datum adds nothing to the ones before it, such as a second plane parallel to the first,
- the feature is not parallel or perpendicular to the primary datum in the nominal part, as the
  characteristic says. Two planes are parallel when their normals are. A plane and an axis are
  parallel when the normal is square to the axis,
- the datums leave the true place open for `true_position`, `concentricity` or `profile_surface`,
  or the true direction open for the axis of a hole or shaft.

For example, a hole square to plane A needs two more datums for its true position, such as A, the
axis B and a side face C. With A and B alone it could be anywhere on a circle around B. A hole on
the axis B needs only B. A pin hole across a shaft needs a datum that stops the shaft from
turning, such as the flat C in `shaft.json`.

### Datum frame

`datum_frame(value, datums)` returns the origin and the x, y and z axes that a list of letters
defines, for example `datum_frame(value, ['A', 'B', 'C'])`. A plane counts with its normal, a hole
or shaft with its axis.

1. **z** is the direction of the primary datum.
2. **x** comes from the first datum that stops a turn about z. If its direction is square to z, x is
   that direction. If it is an axis along z next to an earlier axis along z, x points from the
   earlier axis to it. In both cases the part along z is removed. When no datum stops the turn, x
   is the axis of the part that is most square to z, in the order X, Y, Z when two are equal.
3. **y** is z cross x.
4. The **origin** is set along x, y and z one by one, each by the first datum that can. A plane can
   along its normal, at its point. An axis can along both directions square to it, at the middle of
   its length. Along a direction that no datum sets, the origin is level with the primary datum's
   point, and no result depends on it.

For a real part, fit each datum on its own by least squares: the plane through the points, or the
measured axis. Then pass the results as `measured`, a point and a direction for each letter:

- the point is the mean of the points of a plane, or the place on the measured axis halfway between
  the outermost points along it,
- the direction has the same sense as in the record: out of the material, or from `origin_m` to
  the other end.

The part may be anywhere, but not mirrored. Which datum gives which part of the frame still
follows from the nominal geometry, so noise cannot change it. The primary datum wins over the
secondary one, and that over the tertiary one. A feature has its true place where its coordinates
in the measured frame are those it has in the nominal frame.

In `housing.json`, A is the mounting face at the back, B the bearing bore and C the right side.
Datum A points along -Z, because that is out of the material there. In millimeters:

| | Part coordinates | In the frame A, B, C |
| --- | --- | --- |
| Origin | (0, 0, 0) | (0, 0, 0): x and y from B, z from A |
| x, y and z axis | (1, 0, 0), (0, -1, 0), (0, 0, -1) | |
| Middle of `screw-hole-1` | (22, 22, 10) | (22, -22, -10) |
| `origin_m` of `front-face` | (0, 0, 20) | (0, 0, -20) |

In `shaft.json`, the frame A, B, C has its origin at (0, 0, 30): x and y from the axis A, z from the
shoulder B. The turn comes from the flat C, though C does not set the origin.

## `tolerance-stackup-spec`

A chain of dimensions leads from one side of a gap to the other.

| Field | Meaning |
| --- | --- |
| `gap_direction` | Direction in which the gap is measured |
| `contributors` | 1 to 256 dimensions, see the next table |
| `min_gap_m`, `max_gap_m` | Limits of the gap, which themselves pass. Null for no limit, but not both. A gap below 0 is interference, so a press fit has limits below 0 |
| `cpk_target` | Smallest Cpk that passes, 0.01 to 10 |
| `sample_count` | Simulated assemblies, 2 to 100000 |
| `seed` | The only source of randomness, 0 to 4294967295 |

| Field of a contributor | Meaning |
| --- | --- |
| `id`, `part_id` | Its own name, and the part that has the dimension. `part_id` is null when no part has it |
| `nominal_m` | Length, 0 or more. 0 suits an offset that should not exist |
| `plus_tol_m`, `minus_tol_m` | How far the length may lie above and below, both as positive numbers |
| `direction`, `sign` | The line of the dimension, and whether the chain runs along it (`1`) or against it (`-1`) |
| `distribution` | `normal`, `uniform` or `triangular` |

The length of a contributor lies between `nominal_m - minus_tol_m` and `nominal_m + plus_tol_m`. A
fit with both limits on one side needs another nominal length: 10 mm with -0.005 and -0.014 mm is
9.995 mm with plus 0 and minus 0.009 mm.

**Gap.** Each contributor has a sensitivity `s`, which is `sign` times the dot product of
`direction` and `gap_direction`. The gap is the sum of `s` times the length. For example, 10 mm
along (0, 0.6, 0.8) with sign -1 and a gap along +Z has `s` -0.8 and takes 8 mm from the gap. A
tolerance of 0.05 mm on it changes the gap by 0.04 mm. Directions do not vary, so tilting parts
are not covered. Nothing checks that the chain also closes sideways.

**Distributions.** Lengths are independent of each other. With `middle` as the middle of the two
limits and `half` as half the distance between them, every distribution has its mean at `middle`,
also when plus and minus differ. The nominal length is not the most likely one then.

| `distribution` | Standard deviation | Lengths outside the limits |
| --- | --- | --- |
| `normal` | `half / 3` | 0.27 %, which are not cut off |
| `uniform` | `half / sqrt(3)` | none |
| `triangular`, highest at `middle` | `half / sqrt(6)` | none |

`sensitivity(value, contributor)` and `contributor_statistics(contributor)` return these numbers.

**Results.** The worst case adds the most and the least that each contributor can give. The mean
of the gap is the sum of `s` times the means, and its variance is the sum of `s` squared times the
variances. Cpk is the distance from the mean to the nearer limit, divided by three standard
deviations. It is below 0 when the mean lies outside the limits. A limit that is null does not
count. The record names no random number generator, so a simulated result has to name its own.

In `stackup.json`, a bearing and a spacer lie in a housing 20 mm deep. In millimeters:

| Contributor | `s` | Limits | Mean | Standard deviation |
| --- | --- | --- | --- | --- |
| `housing-depth`, `normal` | 1 | 20 to 20.1 | 20.05 | 0.016667 |
| `bearing-width`, `uniform` | -1 | 6.88 to 7 | 6.94 | 0.034641 |
| `spacer-length`, `triangular` | -1 | 12.65 to 12.75 | 12.7 | 0.020412 |
| Gap | | 0.25 to 0.57 | 0.41 | 0.043525 |

The nominal gap is 0.3 mm. With limits of 0.05 and 0.6 mm, the upper one is nearer to the mean:
Cpk is 0.19 / (3 * 0.043525) = 1.455, which passes the target of 1.33.

A record is refused when all contributors with a tolerance are square to the gap, because then
nothing varies. A nominal gap outside its limits is accepted, since showing that is the purpose of
a stack-up.

## Relation to drawing standards

The names follow the usual vocabulary of drawings to ASME Y14.5 and ISO 1101. The meanings are the
ones on this page, chosen so that a program needs no further decision. They are simplified, the
two standards differ from each other, and no record or result shows conformity with either.
Notable choices:

- `concentricity` compares axes, not the middle points of opposite surface points.
- Both limits of a size apply to a whole cylinder, not to single cross-sections.
- Datums are fitted by least squares, not placed against the highest points.
- Datums have no modifier, so a datum that is smaller or larger gives no extra movement.
- There are no slots, cones, spheres, patterns, projected zones, common datums or runout.

## What a consumer must still check

A valid record is a consistent request. It does not show that the CAD model has these features,
that a part was measured, or that the tolerances suit its purpose. A consumer reports which points
belong to which feature, and refuses a feature with too few points to fit.
