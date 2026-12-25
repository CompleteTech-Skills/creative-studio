# Typography and signage contracts

Three strict, versioned records describe lettering: how a text is set, how its letters become
solid, and the plate of a sign. This foundation only validates them. It reads no font, places
no letter, builds no mesh and cuts no plate.

```sh
python scripts/typography.py capabilities
python scripts/typography.py validate --file examples/typography/badge.json
python scripts/typography.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the names, conventions and
limits below and what is not built yet.

`validate` needs `requirements-rig.txt`, but not NumPy, Pillow or a font library. It checks one
record, then the size and SHA-256 of every file the record declares. Paths start from `--root`,
which defaults to the record's folder. Links are refused. Failures print a JSON error to stderr
and exit with status 2. An error names the place in the record. It never repeats a rejected
value, an unknown field name or a local path.

## Records

Definitions live in `scripts/typography_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example in `examples/typography/` |
| --- | --- | --- |
| `typography-layout-spec` | Text, font, size, spacing, alignment and an optional curve | `badge.json` |
| `typography-extrude-preset` | Depth, bevel and curve detail of 3D letters | `letters.json` |
| `cad-signage-spec` | Plate, relief, manufacturing minimums, text position and holes | `nameplate.json` |

- Every field is required except `extensions`, a list of namespaced payload files as in the
  Model3D records. A part that does not apply is null.
- Whole numbers must be written without a decimal point.
- Field names end in their unit: `_m` meters, `_deg` degrees, `_em` multiples of `size_m`.
- `conventions` repeats the units, axes and references. A record with a different block is
  refused, so convert first.
- All records use +X to the right and +Y up as the reader sees the text, and +Z toward the
  reader. These are the axes of canonical meshes.

Version 1 can grow only by optional fields, so that existing records stay valid. The absence of
such a field means "not stated". A field that needs a new axis or reference states it itself,
because `conventions` stays fixed. Anything else needs a new `schema_version`.

## `typography-layout-spec`

| Field | Meaning |
| --- | --- |
| `text` | 1 to 256 characters; `\n` starts a new line |
| `font` | `source` is `builtin:geometric-sans` with `file` null, or `file` with a file record |
| `size_m` | Height of the em square, 0.001 to 100. Capital letters are lower than that |
| `tracking_em` | Extra space between two neighboring glyphs, -0.5 to 10. None follows the last glyph of a line |
| `leading_em` | Distance from one baseline to the next, 0.1 to 10 |
| `alignment` | `left`, `center`, `right` or `justify` |
| `line_width_m` | Width at which lines wrap. Null when only `\n` breaks lines |
| `curve` | What the baseline follows, see below |

**Text.** One character is one glyph, and glyphs run from left to right with the pair kerning
of the font. There is no text shaping. Right-to-left letters, combining marks, joiners and
control characters are therefore refused; write accents as composed characters. Some other
scripts, such as conjoining Hangul letters, also need shaping, and this check does not know
them all. The built-in font has only printable ASCII. A reader must refuse a character that
the font lacks instead of drawing an empty box.

**Font file.** `path`, `sha256` and `bytes`, at most 32 MiB, ending in `.ttf` or `.otf`. The
hash allows exactly one file. `validate` also checks that it starts like a single TrueType or
OpenType font, so collections and web fonts are refused. A variable font is used in its default
style. The repository ships no font file, and a record says nothing about the license of one.

**Lines.** The first baseline is at y 0, and the next ones lie below it. A line wraps at the last
space that fits, and that space is dropped. All other spaces count. A word that is wider than
`line_width_m` is an error.

| `alignment` | Without a curve, x 0 is | On a curve, the line |
| --- | --- | --- |
| `left` | the start of every line | starts at the start of the curve |
| `center` | the middle of every line | has its middle halfway along the curve |
| `right` | the end of every line | ends at the end of the curve |
| `justify` | the start of every line | starts at the start and ends at the end |

`justify` needs `line_width_m` or a curve. Without a curve it widens the spaces of a line
equally until the line is `line_width_m` wide. The last line before `\n` or the end of the text,
and a line without a space, stay aligned to the left. On a curve it widens every gap between two
glyphs equally. On a full circle the first and the last glyph would then touch, so use a smaller
sweep.

### Curves

| `type` | Fields |
| --- | --- |
| `none` | None |
| `arc` | `radius_m`, `start_deg` and `sweep_deg`, `glyph_fit`. The center is the origin |
| `cubic_bezier` | `points_m`: 4 points, and 3 more for each further piece, up to 64 pieces; `glyph_fit` |
| `polyline` | `points_m`: 2 to 1024 points; `glyph_fit` |

- Angles count counterclockwise from +X. A positive `sweep_deg` runs counterclockwise.
- The tops of the letters lie to the left of the curve's direction. For text over the top of a
  badge, start at 180 and sweep by -180. For text under it, start at 180 and sweep by 180.
- Positions are measured along the curve. With `glyph_fit` `rigid`, a glyph keeps its shape: the
  middle of its advance lies on the curve, and the glyph takes the direction of the curve there.
  At a corner of a polyline, the edge that starts there gives the direction.
- With `bent`, every outline point moves on its own: `x` is the distance along the curve, and
  `y` is the distance to the left of it. This needs a smooth curve. A polyline is refused, and
  Bezier pieces must meet within 1 degree.
- Text on a curve has one line and no `line_width_m`. Text that is longer than its curve is an
  error, because the record cannot know the width of the glyphs.
- On a counterclockwise arc the letters point to the center, so the radius must exceed `size_m`.
- In each Bezier piece, every control point must lie further along the line from start to end
  than the one before, by at least 0.1 % of its length. The piece then never stops or turns
  back. Split a piece that does.

Letters can still overlap or fold on the inner side of a tight Bezier curve. Whoever places
them has to refuse that.

## `typography-extrude-preset`

| Field | Meaning |
| --- | --- |
| `extrude_depth_m` | Whole thickness of the letters, bevels included, 0.00001 to 10 |
| `bevel_depth_m` | Size of each bevel; 0 for none. Less than half of `extrude_depth_m` |
| `bevel_segments` | Pieces of each bevel, 1 to 32 |
| `bevel_profile` | `chamfer`, `fillet` or `step` |
| `miter_limit` | Longest move of a corner in a bevel, 1 to 2.5 times the move of its edges |
| `curve_segments` | Straight pieces for each curve of a glyph outline, 1 to 64 |
| `max_points_per_glyph` | A glyph with more points is an error, 3 to 4096 |

- The back of the letters is at z 0 and the front at z `extrude_depth_m`.
- The side wall follows the glyph outline. The front and the back both have a bevel, which goes
  as far inward as it is deep. So the letters never get wider than the layout, and a stroke must
  be wider than twice `bevel_depth_m`.
- `bevel_steps` in `typography_contracts.py` returns the exact points of a bevel. A chamfer is
  straight. A fillet is a quarter circle that rounds the edge. A step has `bevel_segments` equal
  steps, each first inward and then toward the face.
- The miter limit is the one of SVG: a corner with the angle `a` moves `1 / sin(a / 2)` times as
  far as its edges. A sharper corner moves only `miter_limit` times as far.

## `cad-signage-spec`

| Field | Meaning |
| --- | --- |
| `plate` | `shape`, `width_m`, `height_m`, `thickness_m` and the fields of the shape |
| `emblem_mode` | `embossed_boss` raises the letters, `recessed_engrave` cuts pockets, `through_stencil` cuts through |
| `relief_depth_m` | Height of raised letters or depth of pockets. Null for a stencil |
| `min_residual_wall_thickness_m` | Least material that may be left, 0.001 or more |
| `min_stroke_width_m` | Least width of a stroke of the lettering, 0.0008 or more |
| `text_anchor`, `text_offset_m` | Where the lettering sits, see below |
| `mounting_holes` | Up to 64 holes with `screw` `M3` or `M4` and `position_m` |
| `plate_material_slot`, `lettering_material_slot` | Two different names for the surfaces of the plate and those that the letters add or cut |

| `shape` | Outline |
| --- | --- |
| `rect` | Rectangle |
| `stadium` | The two shorter sides are half circles. Equal width and height make a disc |
| `chamfered` | Rectangle whose front edge is cut at 45 degrees, `chamfer_m` deep and wide |
| `curved_collar` | Rectangle bent around a vertical cylinder that has the radius `back_radius_m` |

- The origin is the center of the front face, before any chamfer. The plate extends from there
  toward -Z.
- A collar measures `width_m` and every x around its front face, so lettering keeps its size
  there. It covers at most 350 degrees. Holes and relief point straight at the axis, which is
  `back_radius_m + thickness_m` behind the origin.
- `outline_center` puts the center of the box around the drawn outlines at `text_offset_m`.
  `layout_origin` puts the origin of the layout there, which suits an arc around the middle of
  a round sign.
- The holes are the medium clearance holes of ISO 273: 3.4 mm for M3 and 4.5 mm for M4.
- The least wall applies behind a pocket, to the whole plate, between two holes, and between a
  hole and the edge of the front face. On a collar the distances at the back count, where they
  are smallest.

The record does not name its layout. Whoever builds the sign gets both records and has to check
what depends on the glyphs:

- The lettering stays on the front face and off the holes, with the least wall in between.
- Every stroke is at least `min_stroke_width_m` wide.
- In a stencil, the inside of letters such as `O` and `A` falls out. The record has no field for
  bridges.

## What a consumer must still check

A valid record is a consistent request. It does not show that a font can be read, that a text
fits, that a mesh is watertight or that a sign can be made. A font can also be damaged after its
first bytes. `read_font` in `scripts/typography.py` returns the declared bytes after the checks
above, with errors that never show a local path.
