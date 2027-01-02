# Sheet Nesting Input and Export Contract

`scripts/cad_cam.py nest` packs nominal millimetre part contours onto one or
more rectangular sheets, applies cutter kerf compensation via
`cad_sheet_nest.nest_kerf`, and exclusively publishes a complete set of SVG,
ASCII DXF and JSON report files.

```bash
python scripts/cad_cam.py nest \
  --parts PARTS.json \
  --spec NEST.json \
  --destination OUT_DIR
```

Milling and tool-motion planning (`scripts/cad_cam_mill.py`) are separate and
unchanged.

## Nesting spec (`NEST.json`)

The spec is validated with `cad_cam_contracts.validate_spec` using the
`sheet-nest-spec` contract (schema version `1`, maximum `65536` bytes):

- `width_mm`, `height_mm`: positive finite numbers in millimetres (`<= 1e9`).
- `kerf_mm`: nonnegative finite number in millimetres (`<= 1e9`).
- `edge_margin_mm`: nonnegative finite number in millimetres (`<= 1e9`) leaving
  positive usable width and height (`2 * edge_margin_mm < min(width_mm, height_mm)`).
- Exactly one rotation control:
  - `rotations_deg`: nonempty unique subset of `[0, 90, 180, 270]`.
  - `rotation_step_deg`: positive number `<= 360` generating `k * step < 360`
    for `k = 0, 1, ...`. The expanded angle list must contain at most `32`
    angles (matching `cad_sheet_nest.nest`); smaller steps are rejected rather
    than silently truncated.

## Local parts input (`PARTS.json`)

`PARTS.json` is a local UTF-8 JSON object (maximum `4194304` bytes) with exact
schema version `1`, `kind` `"sheet-nest-parts"`, and `units` `"mm"`:

- `parts`: nonempty array of `1` to `256` part objects with no extra fields.
  - `id`: unique nonempty string containing only
    [XML 1.0 characters](https://www.w3.org/TR/xml/#charsets) so the SVG can
    preserve it exactly. Tab, line feed and carriage return are allowed.
    Other characters below U+0020, lone surrogates, U+FFFE and U+FFFF cause
    a `CAD_CAM_PARTS` error before nesting. The DXF XDATA field must fit in
    255 ASCII bytes, including `part_id=` or `part_id_json=` and any JSON
    quotes and escapes. Printable ASCII IDs can contain up to 247 bytes.
    Other IDs are measured after ASCII JSON encoding.
  - `outer`: array of `3` to `256` finite `[x, y]` coordinate pairs in
    millimetres forming a simple, non-degenerate outer contour. A duplicate
    closing vertex is allowed and normalized.
  - `holes` (optional, default `[]`): array of interior cutout rings, each a
    simple, non-degenerate ring of `3` to `256` finite `[x, y]` coordinate
    pairs in millimetres strictly contained inside `outer` and pairwise
    disjoint.

Outer and hole coordinates must fit in finite double-precision floats.
Integer coordinates must convert exactly. A decimal that rounds to a different
integer, including a nonzero value that underflows to zero, is also rejected.
Oversized integers and values rounded to a different integer produce
`CAD_CAM_PARTS` at the affected vertex.

### Worked millimetre example (including a hole)

```json
{
  "schema_version": 1,
  "kind": "sheet-nest-parts",
  "units": "mm",
  "parts": [
    {
      "id": "plate-a",
      "outer": [[0, 0], [40, 0], [40, 30], [0, 30]],
      "holes": [
        [[10, 10], [22, 10], [22, 18], [10, 18]]
      ]
    },
    {
      "id": "tab-b",
      "outer": [[0, 0], [20, 0], [20, 15], [0, 15]],
      "holes": []
    }
  ]
}
```

With a `100 x 60 mm` sheet, `kerf_mm = 0.4`, `edge_margin_mm = 5`, and
`rotations_deg = [0, 90]`:

- `plate-a` nominal outer area is `40 * 30 = 1200 mm^2` and hole area is
  `12 * 8 = 96 mm^2`, giving `1104 mm^2` nominal solid area.
- `plate-a` compensated outer cut centerline expands by `+0.2 mm` per side to
  `40.4 x 30.4 mm` (`1228.16 mm^2`).
- `plate-a` compensated inner cut centerline shrinks by `-0.2 mm` per side to
  `11.6 x 7.6 mm` (`88.16 mm^2`).
- `tab-b` nominal solid area is `20 * 15 = 300 mm^2`.
- Both parts fit on `1` sheet (`total_sheet_area_mm2 = 6000 mm^2`).
- `material_utilization_pct = (1104 + 300) / 6000 * 100 = 23.4%`.

## Output bundle

All files are staged inside a private temporary directory beside
`--destination` and published atomically without replacing an existing file,
directory or symlink. Any validation, nesting or destination conflict fails
with exit code `2` and structured JSON on `stderr`, leaving no partial output.

For `M` sheets (`sheet_index` `0..M-1`, zero-padded to `max(2, len(str(M)))`
digits):

- `sheet-01.svg`, ..., `sheet-MM.svg`:
  - Root `<svg>` in millimetres (`width`, `height`, `viewBox="0 0 W H"`).
  - Closed `<path d="M ... L ... Z">` elements using exact placement
    coordinates formatted with `.17g` precision.
  - Each placed part is grouped with `data-part-id`, `data-sheet` and
    `data-rotation-deg`. Each path carries `data-part-id`, `data-cut-role`
    (`outer` or `hole`), and `data-hole-index` for holes.
- `sheet-01.dxf`, ..., `sheet-MM.dxf`:
  - Strict ASCII DXF (`$ACADVER` `AC1015`, `$INSUNITS` `4` for millimetres)
    with a `TABLES` `APPID` entry for `HATCH_CAM`.
  - One explicitly closed `LWPOLYLINE` (group `70 = 1`) per outer or inner cut
    ring on layer `OUTER` or `INNER`, with exact `.17g` vertex coordinates.
  - Extended entity data (`XDATA`, app `HATCH_CAM`) records `part_id=<id>` (or
    `part_id_json=<ascii-json>` for IDs containing non-ASCII characters,
    tab, line feed, carriage return or DEL),
    `role=outer` or `role=hole`, and `hole_index=<idx>` for holes.
- `report.json`:
  - Deterministic JSON report containing `schema_version`, `kind`
    (`"sheet-nest-report"`), `units` (`"mm"`), sheet parameters, expanded
    `rotations_deg`, `sheets_used`, `total_sheet_area_mm2`,
    `nominal_solid_area_mm2`, `material_utilization_pct`,
    `utilization_definition`, per-sheet file/part listings (`sheets`), and
    ordered `placements` with `id`, `sheet`, `rotation_deg`, `translation_mm`,
    `outer` and `holes`.

## Utilization definition

`material_utilization_pct` counts **nominal solid part area** (sum of each
part's outer ring area minus the sum of its interior hole areas) divided by the
**full area of all sheets used** (`sheets_used * width_mm * height_mm`),
expressed as a percentage. Kerf allowance is not counted as part material, and
edge margins are not deducted from sheet area.

## Coordinate convention

SVG, DXF and `report.json` share the same millimetre XY coordinates directly
from placement output so round-trip comparisons match vertex for vertex.
