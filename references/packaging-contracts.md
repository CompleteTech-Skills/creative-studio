# Packaging dieline and fold plan contracts

Two strict, versioned records describe a package that is cut from flat board: the blank with its
cut and crease lines, and the order in which it folds. This foundation only validates them. It
draws no dieline, finds no overlapping panels, folds no mesh and places no artwork.

```sh
python scripts/packaging_cli.py capabilities
python scripts/packaging_cli.py validate --file examples/packaging/slotted-box.json
python scripts/packaging_cli.py validate --file PLAN.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions, limits
and tolerances below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record, then the
size and SHA-256 of every file the record declares. For a fold plan it also checks the dieline and
whether the two fit together. Paths start from `--root`, which defaults to the record's folder.
Links are refused. Failures print a JSON error to stderr and exit with status 2. An error names the
place in the record, such as `/panels/0/edges/3`. It never repeats a rejected text, a name from the
record, an unknown field name or a local path.

The script is not called `packaging.py`, because that file would hide the Python package
`packaging` from other libraries.

## Records

Definitions live in `scripts/packaging_contracts.py`. `python scripts/generate_schemas.py` writes
the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/packaging/` |
| --- | --- | --- |
| `packaging-dieline-spec` | Board, bleed, panels with their edges, hinges and glue joints | `slotted-box.json` |
| `packaging-fold-plan` | A dieline file and the timed steps that fold it | `assembly.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. `hinges` and `glue_joints` may be empty.
- Field names end in their unit: `_m` meters, `_rad` radians, `_s` seconds. All are plain numbers,
  so write a right angle as 1.5707963267948966 and a half turn as 3.141592653589793. The rounded
  3.1416 is more than a half turn and is refused.
- Whole numbers, such as an edge number, must be written without a decimal point.
- `conventions` repeats the units, sides and signs. A record with a different block is refused, so
  convert first.

Version 1 can grow only by optional fields, so that existing records stay valid. The absence of
such a field means "not stated". A field that needs a new side or sign states it itself, because
`conventions` stays fixed. Anything else needs a new `schema_version`.

## The drawing

- The drawing shows the blank flat, **seen from the exterior**, the side that is outside on the
  finished package. +X is right and +Y is up. In canonical 3D the drawing lies at Z 0 and the
  exterior faces +Z, toward the viewer.
- Every position is in this one drawing, also grain and anything on the interior face. Someone who
  turns the blank over to look at the interior sees +X run to the left.
- SVG counts Y downward. A writer has to use -y, or the blank comes out mirrored.
- All lines lie in the **middle layer** of the board, halfway through its thickness. The board
  reaches half of `caliper_m` to each side.

## `packaging-dieline-spec`

| Field | Meaning |
| --- | --- |
| `substrate.preset` | `sbs_350gsm` (solid bleached board of 350 g/m²), `e_flute` or `b_flute` (corrugated board with that flute) or `kraft_chipboard` (solid brown board) |
| `substrate.caliper_m` | Whole thickness of the board, 0.00005 to 0.02 |
| `substrate.min_bend_radius_m` | Least radius of the inner face where board is curved without a crease line, 0 to 10 |
| `bleed_m` | How far print reaches beyond the cut edges, 0.002 to 0.05 |
| `panels` | 1 to 2048 flat pieces between the lines, see below |
| `hinges` | Which panel turns about which line, and how far |
| `glue_joints` | Where each glue flap is glued |

The preset only names the kind of board. It implies no number: `caliper_m` and
`min_bend_radius_m` are the values of the real board, and validation does not compare them with the
preset. `min_bend_radius_m` does not apply to creases, which are pressed to fold sharply. Version 1
has no curved panels, so nothing in the record uses this value yet.

**Bleed** covers every point outside all panels that is at most `bleed_m` away from a cut edge. Such
a point continues the print of the nearest point on a panel. In a slot narrower than two bleeds,
the two sides therefore meet in the middle. Print continues across fold lines, so there is no bleed.

### Panels and edges

| Field | Meaning |
| --- | --- |
| `id` | Name of the panel |
| `vertices_m` | 3 to 256 corners `[x, y]`, counterclockwise, each within 10 m of the axes. At most 8192 in all panels together |
| `edges` | The kind of each edge. Edge `i` runs from vertex `i` to the next, and the last one closes the outline |
| `exterior_grain_rad`, `interior_grain_rad` | Direction of the fibers of each face, from 0 to less than pi |

| Kind of edge | Meaning |
| --- | --- |
| `cut` | The board ends here |
| `crease` | The board goes on in another panel and folds here |
| `perforation` | Like a crease, but the line is cut in short pieces, so that it folds or tears easily |
| `glue_flap` | Like a crease, and the child panel behind it is a glue flap |

- **Fold lines have two sides.** A `crease`, `perforation` or `glue_flap` edge appears in both
  panels, with the same two points, the same kind and the opposite direction. The numbers must be
  equal, not only close. A hinge joins the two panels.
- **A line that changes its kind** is split. For a line of 100 mm that is cut for 10 mm, creased for
  80 mm and cut again, add two vertices and write `cut`, `crease`, `cut`. Vertices on a straight
  line are allowed. The sides of `front` in the example are written this way.
- **A line that is cut and creased in turn** along its whole length is one `perforation`. The record
  does not state the lengths of the cuts and ties.
- Several fold lines between the same two panels, as on both sides of a slot, must lie on one
  straight line, within 0.001 mm, and the parent on the same side of it. One hinge covers them all
  and may name any of them.
- An edge is at least 0.1 mm long. Two edges of one panel that are not neighbors stay at least 0.1 mm
  apart and never cross. Neighbors enclose at least 1 degree. A slit without a width is therefore a
  cut line between two panels, never a double line in one panel.
- A rounded corner is written as short edges. Windows, slots inside a panel and curved folds are not
  part of version 1.

**Panels may touch along cut lines and at corners, but may not overlap in the drawing.** `validate`
does not check this and reports `panel_overlaps_checked` as false. Whoever makes a dieline has to
check it.

**Grain** counts counterclockwise from +X in the drawing, for both faces. For solid board it is the
direction of the fibers. For `e_flute` and `b_flute` it is the direction of the flutes, and both
faces must name the same. Flutes that stand upright in the example have the grain 1.5707963267948966.
Panels that a hinge joins are one piece of board, so they must have the same grain.

### Hinges

| Field | Meaning |
| --- | --- |
| `id` | Name of the hinge, used by fold plans |
| `parent_panel`, `child_panel` | The child turns, together with everything that hangs on it |
| `hinge_edge` | Number of the fold edge in the outline of the **parent** |
| `target_fold_rad` | Fold of the finished package, from -pi to pi. 0 is flat, as for a strip to tear off |

A panel is the child of at most one hinge, and hinges may not run in a circle. **The panel that is
never a child stays fixed**, exactly where and as it is drawn. A blank may have several separate
pieces, each with its own fixed panel. The drawing's +Y stays up on the fixed panel, so a box stands
upright and faces the viewer when its front is the fixed panel.

Fold lines that surround a point inside the board, as in a folded web corner or most origami, form
a circle of panels. Version 1 refuses them.

**Sign.** The child turns right-handed about the parent's edge, in the direction in which the
parent's outline runs. In other words:

- **Positive:** the child moves away from the viewer. The interior faces come together and the
  exterior stays outside. Seen from the exterior this is a mountain fold. All folds of an ordinary
  box are positive.
- **Negative:** the child moves toward the viewer, a valley fold.

For example, let edge 1 of a fixed panel run from (0.1, 0) to (0.1, 0.05), so that its child lies
to the right. The point (0.13, 0.02) of the child then goes to:

| `target_fold_rad` | Position |
| --- | --- |
| 0 | (0.13, 0.02, 0) |
| pi / 2 | (0.1, 0.02, -0.03) |
| pi | (0.07, 0.02, 0) |
| -pi / 2 | (0.1, 0.02, 0.03) |

A second panel hangs on the first child, on the line from (0.16, 0) to (0.16, 0.05). With both
folds at pi / 2, its point (0.19, 0.02) goes to (0.07, 0.02, -0.06). Each hinge turns in the frame
of its parent, so a fold is always measured from flat between the two panels.

`panel_poses` in `scripts/packaging_contracts.py` returns the rotation and translation of every
panel for any folds, and `place_point` applies one.

### Thickness

The fold line is an axis without a width in the middle layer. The record adds **no allowance for
bending**: panels keep their drawn size, and the drawing has to contain every allowance already.

- Between two parallel folds of 90 degrees, the inside is one caliper shorter than the drawn
  distance, and the outside is one caliper longer. The example has board of 1.5 mm and is 140 mm wide
  inside. Its front is therefore drawn 141.5 mm wide, and the box is 143 mm wide outside.
- A point at the height `h` above the middle layer keeps that height, from `h` = `caliper_m / 2` on
  the exterior face to `-caliper_m / 2` on the interior face. `place_point` accepts (x, y, h).
- On the inner side of a fold by the angle `a`, the solid boards of the two panels would run into
  each other. Whoever builds solid panels ends each inner face `caliper_m / 2 * tan(|a| / 2)` before
  the fold line. For 1.5 mm board that is 0.75 mm at 90 degrees and 1.299 mm at 120 degrees. If each
  outer face goes as far beyond the line, the corner is closed.
- At pi and at -pi, the child has the same position: its middle layer lies in that of the parent.
  Validation accepts such a fold, but solid board has no room for it. For board that is folded back
  flat, draw a strip as wide as one caliper between two folds of 90 degrees. The faces of the two
  panels then touch. A builder of solid panels must refuse a fold that leaves no room.
- Where one flap lies over another, their fold lines are one caliper apart. In the example, the
  fold lines of the outer flaps lie 1.5 mm further out than those of the inner ones.

Real board behaves a little differently at a crease. Take the allowances from its supplier or from a
sample.

### Glue joints

Each child of a `glue_flap` line needs exactly one entry.

| Field | Meaning |
| --- | --- |
| `id` | Name of the joint, for example the number printed on the flap and on its partner |
| `flap_panel` | The glue flap |
| `target` | `panel`, `edge` and `face`, or null |

- `target.edge` is the `cut` edge of the target panel that the crease of the flap meets.
- `target.face` is the face of the target panel that gets the glue: `interior` for a flap inside the
  package, `exterior` for one outside.
- `target` is null when the crease of the flap meets no edge in this record: its partner is on
  another sheet, or the flap is glued to the middle of a panel.

**When a joint is closed.** Its gap is the greater of the distances from the two ends of the flap's
crease to the target edge, in the middle layer. `joint_gap` returns it. At the target folds, the gap
may be at most one caliper plus 1 mm, because a flap that lies inside starts one caliper further in.
In the example it is 1.5 mm. In a paper model without allowances it is 0. The flap must also lie on
its target: each of its corners is at most that far from the middle layer of the target, and the mean
of its corners falls inside the target's outline. Otherwise the record is refused, which finds a
wrong sign or a wrong edge. Validation does not compare `face` with the folded position.

A joint between two separate pieces is not checked, because the record does not state where one piece
is held against the other. A blank without glue joints, such as an open tray, is valid.

Validation does not check whether folded panels run into each other.

## `packaging-fold-plan`

| Field | Meaning |
| --- | --- |
| `dieline` | `path`, `sha256` and `bytes` of one `packaging-dieline-spec`, at most 4 MiB |
| `steps` | 1 to 256 steps in the order of `start_s` |
| `step_name` | Name of the step, different for each |
| `start_s`, `duration_s` | Start from 0, and length from 0.001. No step ends after 120 |
| `hinges` | The hinges that the step moves: `hinge` and `end_fold_rad` |

- At time 0 every hinge is flat, whatever its target is.
- A step moves a hinge from the fold it has to `end_fold_rad`. That is the whole fold measured from
  flat, not the amount that the step adds. It may go past the target or below 0 for a while.
- The fold changes evenly over the step. Before and after, the hinge rests. `folds_at` returns the
  folds at any time.
- Steps may overlap in time, but not for the same hinge. The next step for a hinge may start exactly
  when the last one ends.
- At the end, every hinge must be at its `target_fold_rad`, within 0.000001. A hinge that no step
  names stays flat, so its target must be 0.

For example, one step moves a hinge to 0.8 from second 4 to 4.5, and the next one to 1.6 from second
5 to 6. Its fold is then 0.4 at 4.25 seconds, 0.8 from 4.5 to 5 and 1.2 at 5.5 seconds.

A glTF animation turns the short way between two keys. Add a key in the middle of a step that turns
a hinge by more than pi.

## The example

`slotted-box.json` is a plain box of 140 x 100 x 120 mm inside, for board of 1.5 mm: four walls, four
flaps above and below, and a glue flap. The left wall is one caliper narrower than the right one, so
that the glue flap lies inside the back. The sizes were chosen for this guide. The box is not taken
from a box standard and does not claim to follow one. `assembly.json` folds it in seven steps.

## What a consumer must still check

A valid record is a consistent request. It does not show that panels stay clear of each other, flat
or folded, that board can be bent as asked, that a box holds together or that a die can be made.
