# Circuit board and wire harness contracts

Two strict, versioned records describe the electric inside of a machine: circuit boards with their
parts, connectors and heatsinks, and the wires between the connectors. "Harness" means a wire harness
here, not a test or agent harness. This foundation only validates the records and says what their
numbers mean. It routes no cable, builds no board, compares no parts for overlaps and estimates no
temperature.

```sh
python scripts/harness.py capabilities
python scripts/harness.py validate --file examples/harness/harness.json
python scripts/harness.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, limits, wire table and
conventions below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy. It checks one record, then the size and SHA-256
of every file the record declares. Paths start from `--root`, which defaults to the record's folder.
Links are refused. Failures print a JSON error to stderr and exit with status 2. An error names the
place in the record. It never repeats a rejected text, an unknown field name or a local path.

## Records

Definitions live in `scripts/harness_contracts.py`. `python scripts/generate_schemas.py` writes the
matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Examples in `examples/harness/` |
| --- | --- | --- |
| `pcb-assembly-spec` | Boards with holes, parts, connectors and heatsinks, and the air around them | `controller.json`, `motor-driver.json` |
| `wire-harness-spec` | Placed assemblies, chassis boxes, guides, wire types and runs of wires from pin to pin | `harness.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the Model3D
  records. What does not apply is null or an empty list. A missing field is an error, never a default.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_m` meters, `_m_s` meters per second, `_deg` degrees, `_c` degrees
  Celsius, `_w` watts, `_c_per_w` degrees per watt. A `size` or `diameter` is an outer one for a part
  and an inner one for a hole or an opening.
- Data sheets use millimeters: 1.6 mm is `0.0016`. The limits refuse most lengths typed in millimeters
  or centimeters, but not all of them. A height of `0.12` meant as 0.12 cm is accepted as 120 mm. The
  report gives `taut_lengths_m` for each run, which shows a misplaced board or guide at once.
- A direction is a vector of length 1, within 0.00001. Two directions of one item are square to each
  other within the same 0.00001. Write at least six decimals.
- `conventions` repeats the choices of this guide. A record with a different block is refused.

Version 1 may accept more later, but never refuse what it accepts now: optional fields, further names,
higher limits and new combinations. Every record that is valid today stays valid with the same meaning.
The absence of a later field means what this page says now. Such a field may replace a rule of this page,
also one in `conventions`, for the record that has it. Older software refuses that record as unknown
instead of misreading it. Anything else needs a new `schema_version`.

### Files that a record names

`validate` compares each file with its declared size and SHA-256. A file of at most 4 MiB that is itself
one of these two records has to be valid too, and its files are checked in the same way, and so on. The
report counts all `files` and the `linked_records` among them, 256 at most.

- Every harness, also a linked one, is checked against its assemblies: each connector and pin has to exist.
- The paths in every record start from the same `--root`. All records together must agree about each file
  and stay within the limit for the total size.
- An error in a linked record gives the whole way to it, such as `/assemblies/0/assembly/boards/0/up`.
- Any other payload is only compared with its size and hash, whatever it names itself.
  `other_payloads_followed: false` in the report says so. `files_verified` is also true without files.

A later field that names a record has to follow that record's files as well.

## Axes and places

All records use canonical axes: +X right, +Y up, +Z forward, right-handed. Seen from above with x to the
right, z therefore points **down** the page.

A board lies flat in its own coordinates. **y = 0 is its bare top face**, and the material reaches down to
`-thickness_m`. Points on it are `[x, z]`.

| Drawing | How to convert |
| --- | --- |
| Editor with y down the page, seen from the top, such as KiCad | `[x, y]` becomes `[x, z]` as it is |
| Drawing or Gerber file with y up the page, seen from the top | `[x, y]` becomes `[x, -y]` |

The corners run **clockwise as seen from above**, so that a builder knows the outer side of each edge. The
error for the wrong order names both causes, a reversed list and a mirrored drawing. It cannot find a
mirrored drawing whose corners were also reversed, so compare pin 1 of a connector.

`origin_m`, `up` and `forward` place a board in its assembly and an assembly in the harness: where the
inner origin is, and where the inner +Y and +Z point. The inner +X points along `up x forward`. `place`
and `place_direction` do this. A board that stands on its long edge and shows its top face to the front has
`up: [0, 0, 1]` and `forward: [0, -1, 0]`. Gravity points along -Y of the outermost record, so a heatsink
hangs as the harness places it.

## `pcb-assembly-spec`

`environment` is null or gives the air away from the parts: `ambient_c`, `airflow` (`natural` or `forced`)
and `air_speed_m_s`, the speed in front of the fins along them, or null for natural airflow. A part with
thermal data needs it.

### Boards

An outline is a simple polygon of 3 to 512 points, with edges of at least 0.1 mm. Write a round corner as
short edges. `thickness_m` is the whole board. A mounting hole is round and lies inside the outline.
`diameter_m` is the finished hole, and `keepout_diameter_m` is what a screw head, washer or post needs
on both faces. How far these stick out is not in the record, so give posts a box in the harness.

### Components

| Field | Meaning |
| --- | --- |
| `side` | Face that carries the part, `top` or `bottom` |
| `type`, `mounting` | What to draw. They change no rule |
| `center_m`, `turn_deg` | Middle on the board, and the turn about **+Y of the board, from +Z toward +X, on both sides**. Seen from above it is counterclockwise |
| `body` | `box` or upright `cylinder`, `size_m` along its own x and z before the turn, and its lower and upper end |
| `keepout` | `margin_m` on all four sides, and the lower and upper end of the kept space |
| `thermal` | `power_w`, `junction_to_case_c_per_w` and `max_junction_c`, or null |

**Heights count away from the bare face that carries the part**, so they are positive on both sides. Only
the keep-out may start below 0. For a through-hole part on a board of 1.6 mm whose leads stick out by 2 mm,
`bottom_m` is `-0.0036`.

The keep-out has to enclose the body. The middle of a part has to be over the box around its board, and no
part is more than twice as long as the board. A part may reach over the edge.

`keepout_boxes` returns the kept space of all components, heatsinks and connectors as turned boxes in the
coordinates of the assembly.

### Connectors

One entry stands for the header on the board **and** the plug in it, because the wires start at the plug.

| Field | Meaning |
| --- | --- |
| `exit` | The way the wires leave the plug |
| `origin_m` | Middle of the full field of wires, in the plane where they leave the plug |
| `pin_direction` | From pin 1 along its row, square to `exit` |
| `pins` | `columns` (pins in a row), `rows`, their distances, `second_row` and `numbering` |
| `key_side` | Side of the slot or rib that keeps the plug from turning over |
| `housing_size_m` | Outer size of header and plug together: along `pin_direction`, across it, and back from the exit plane |
| `housing_offset_m` | From `origin_m` to the middle of the housing: along `pin_direction`, then `above`. Mostly 0, 0 |
| `straight_m` | Least straight length of the wires in front of the exit plane |

Hold the plug so that the wires come **toward you** and `pin_direction` points to the **right**. Then
`above` and `below` are up and down. Together, `exit` and `pin_direction` leave no turn open, and
`second_row` tells a connector from its mirror image.

- `second_row` is `above`, `below`, `farther_from_exit` or `nearer_to_exit`. The last two are for plugs
  whose wires leave sideways, where the rows lie behind each other. Their housing reaches farther down to
  the board than up, which `housing_offset_m` says.
- `numbering` is `along_rows` (1, 2, 3 in the first row, which has the lowest numbers) or `across_rows`
  (1 in row 1, 2 in row 2, 3 beside 1), as on ribbon cable headers.
- With one row, `row_pitch_m` and `second_row` are null.

`wire_exit` returns the place of the wire of each pin. In `controller.json`, pin 1 of `j2` leaves at
(0.068, 0.017, 0.03825) and pin 4 at (0.068, 0.017, 0.04575).

The housing has to reach the box around its board, within 1 mm. This finds most mistakes in `origin_m`, a
wrong sign of `exit`, and millimeters.

### Heatsinks

A heatsink is one extruded block: a flat base with straight fins that **run along its own z**. It has no
board of its own, but lies on the parts that it `cools`, all on one side of one board.

- `base_size_m` is the size across the fins, then along them. The outer two fins are flush with the base.
- `base_bottom_m` is the height of the face that touches the parts. It is 0 to 10 mm above the body of each
  of them, which leaves room for paste or a pad. `interface_c_per_w` is the resistance of that layer.
- The gap between two fins is `(width - count * thickness_m) / (count - 1)`, at least 0.1 mm. `fin_gap_m`
  returns it: 3.486 mm for 8 fins of 1.2 mm on 34 mm.
- `height_m` of a fin runs from the base to its tip.
- `keepout` reserves space for air. Its `top_m` can be above the tips, so that no cable covers them.
- `emissivity` is that of the surface: about 0.05 for bare and 0.85 for anodized aluminum.

A heatsink and the parts that it cools may touch each other's kept space. Everything else may not.

## `wire-harness-spec`

`assemblies` places board records, each with a path, size and SHA-256. The same record may be placed twice
under two names. `connectors` holds those that sit on no board, such as one on a motor or in a wall, in the
coordinates of the harness. `keepouts` are boxes along the axes that no wire may enter, such as the walls
of a chassis. Build a wall with an opening from several boxes around it.

### Wire types

`awg` is a whole number from 14 to 30. The outer diameter depends on the insulation, so a wire type states
it, with its least bend radius. For stranded UL 1007 wire (PVC, 300 V), `wire_lookup` and `capabilities`
have the usual values:

| AWG | Bare solid conductor | Outer diameter | Least bend radius |
| --- | --- | --- | --- |
| 14 | 1.63 mm | 2.79 mm | 11.16 mm |
| 16 | 1.29 mm | 2.34 mm | 9.36 mm |
| 18 | 1.02 mm | 2.08 mm | 8.32 mm |
| 20 | 0.81 mm | 1.75 mm | 7.00 mm |
| 22 | 0.64 mm | 1.57 mm | 6.28 mm |
| 24 | 0.51 mm | 1.42 mm | 5.68 mm |
| 26 | 0.40 mm | 1.30 mm | 5.20 mm |
| 28 | 0.32 mm | 1.19 mm | 4.76 mm |
| 30 | 0.25 mm | 1.12 mm | 4.48 mm |

The outer diameters are the largest nominal ones in
[a maker's table](https://media.iewc.com/SpecificationSheets/UL1007-1569-1581_SS.pdf). An odd gauge gets the
values of the next thicker even one. The bare diameter follows from the definition of the gauge,
`0.127 mm * 92^((36 - awg) / 39)`, and the outer one has to be greater. The bend radius is 4 to 100 times the
outer diameter. For a wire of a ribbon, `outer_diameter_m` is the thickness of the ribbon.

### Runs

A run is one or more wires that lie together all the way from one connector to another: a single wire, a
bundle or a ribbon cable. Everything a router needs to keep apart is a run.

| Field | Meaning |
| --- | --- |
| `start`, `end` | `assembly` and `connector`. `assembly` is null for a connector of the harness |
| `section` | `bundle` with its diameter in both sizes, or `ribbon` with width and thickness. Outer sizes, sleeve included |
| `min_bend_radius_m` | On the inner side of the bend, see below |
| `clearance_m` | Least distance from everything that the run may not touch |
| `slack_factor` | 1 to 4, see below |
| `passes` | Guides in the order from start to end |
| `wires` | From `start_pin` to `end_pin`, with a color and a `stripe` or null. A ribbon lists them in order across it |

- **Each pin is used once** in the whole harness. Two wires in one contact and splices are refused for now.
- **Branches:** runs that pass the same guides form a trunk, and part after the last guide that they share.
- **Colors** are the letter codes of IEC 60757. `capabilities` gives an sRGB color for each. The code `GNYE`
  is the color `GN` with the stripe `YE`.
- **Bundle diameter:** it cannot be below the sum of the two thickest wires, nor below the root of the sum of
  all squared diameters. `bundle_diameter_m` estimates it as 1.25 times that root, or as that sum if greater.
  For equal wires this is never too small. Four wires of 1.57 mm need 3.79 mm, and the estimate is 3.93 mm.
- `netlist` lists every wire with both of its pins.

### Bend radius

**The bend radius is that of the inner side of the bend**, as cable makers state it, not that of the center
line. A curve through the middle of a run therefore needs a radius of at least

`min_bend_radius_m + thickness_m / 2`

which `center_line_radius_m` returns. For the four-wire bundle in the example, that is 15.75 mm instead of
13.5 mm.

A run cannot state less than any of its wires, nor less than 3 times its own thickness. The 3 is the least
value in [NASA-STD-8739.4A](https://standards.nasa.gov/sites/default/files/standards/NASA/A/3/nasa-std-87394a_w_change_3.pdf),
Table 7-1, for harnesses with AWG 10 or thinner. The same table calls 10 the optimum. These values are for
cables that stay still. For one that moves, state the greater radius of its data sheet: the maker of the
ribbon in the example gives
[about a million cycles at 22 mm](https://multimedia.3m.com/mws/media/2234507O/3m-cables-and-accessories-selection-guide.pdf).

### Clearance

`clearance_m` is measured **between outer surfaces**, never from a center line. It holds between a run and

- every keep-out, board and housing, except the two connectors that it is plugged into,
- **every other run**, a bundle or a ribbon. Boxes alone cannot show that two cables cross.

`run_distance_m` returns the distance for two runs: the greater of their two values, or 0 if they share a
guide or a connector. Those may touch, because they are strapped or plugged in together, but one may not
go through the other. For a ribbon, use its real flat shape. A round tube of its thickness is too small, and
one of its width too large.

### Guides

A guide is a clip or a grommet: an opening that a run goes straight through. `origin_m` is its middle, and
`axis` its direction. `opening.size_m` is the inner size along `across`, then square to `across` and `axis`.
A run is straight for `length_m`, half of it on each side. Every run has to fit alone, and the wires of all
runs together have to fit by their area. A round opening has to take a ribbon diagonally.

In a pass, `direction` says whether the run goes along `axis` or against it.

### How a ribbon lies

A ribbon **bends only about its width**. Sideways it is stiff: a ribbon of 12.7 mm that turned in its own
plane with a radius of 20 mm would have to stretch by 32 % at its edge. So the way it lies matters at every
place:

- At a connector, its width lies along `pin_direction`. The columns of the first and the last wire show
  which way round, so they have to differ.
- In a guide, its width lies along `across`, which must not be null. `first_wire_side` says at which end of
  `across` its first wire is.

`run_frames` turns this into one list for a router. Each entry has the point, the direction of travel, the
straight length before and after it, and for a ribbon the direction `across` from its first to its last wire.
With it, the last entry fixes how a ribbon enters a wall connector: place, direction and roll.

Between two entries, a ribbon may twist. Twisting stretches its edges, by 0.15 % for 30 degrees and 1.4 % for
90 degrees over 60 mm for the ribbon of the example. The record has no limit for this.

### Slack

The **taut length** of a run is the length of the straight lines from its start point through the middles of
its guides to its end point. `taut_length_m` returns it. A finished center line is at least `slack_factor`
times that long. When the shortest line that keeps all bends and distances is already longer, nothing is
added. 1 asks for no slack. Write 5 % as `1.05`.

This is the length of the center line. The wires also spread from the plug to their pins, so a cut length is
the job of the router.

## The examples

`harness.json` joins a controller and a motor driver through a wall. A ribbon with 10 wires passes a slot, a
bundle of four a grommet, and a bundle of three goes to a motor. The sizes come from data sheets of
[JST XH](https://static6.arrow.com/aropdfconversion/1248257e9fc7b70c137bd836a2a561c241878792/exh-h.pdf) and
[JST VH](https://www.mouser.com/datasheet/2/564/eVH-3433487.pdf) connectors and of the ribbon cable
[3M 3365](https://www.mouser.com/datasheet/2/1/ts0080-2066660.pdf), where these give them. The other sizes
are typical values. The boards are made up.

## What a consumer must still check

A valid record is a consistent request. It does not show that a route exists, that parts do not overlap,
that a plug fits its wires or that a heatsink is large enough. A few things to know:

- A keep-out can cover a connector's exit. No route exists then, so say which box is in the way.
- For a curve between two entries of `run_frames`, both a too long and a too short tangent make the bend too
  tight. For a cubic Hermite arch between two exits that point the same way, 60 mm apart, the least radius is
  27.7 mm with tangents of 2.1 times the distance, 11.3 mm with 6 times, and 2.5 mm with 0.5 times.
- The record does not say which connector moves with a joint.
