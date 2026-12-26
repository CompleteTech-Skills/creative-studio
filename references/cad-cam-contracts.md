# CAD/CAM contracts

Four strict, versioned records describe how a designed part is made: milled, cut from a
sheet, 3D printed or joined with printed snap fits. This foundation validates records. It
does not plan a toolpath, write G-code, pack a sheet, build a mesh or drive a machine.

```sh
python scripts/cad_cam.py capabilities
python scripts/cad_cam.py validate --file examples/cad-cam/milling.json
```

`capabilities` needs only the Python standard library. It lists the records, conventions,
allowed names and limits, and what is not built yet. It looks for no external tool, because
none of these records needs one.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record,
then the size and SHA-256 of every file the record declares. Those paths start from
`--root`, which defaults to the record's folder. Failures print a JSON error to stderr and
exit with status 2. An error names the place in the document, such as
`/cutter_diameter_mm`, and never repeats a rejected text, an unknown field name or a local
path.

## Records

Definitions live in `scripts/cad_cam_contracts.py`. `python scripts/generate_schemas.py`
writes the matching `profiles/*.schema.json` files, and CI runs it with `--check`. Each
field's meaning is in its schema.

| Kind | Contents | Example |
| --- | --- | --- |
| `cnc-toolpath-spec` | Stock, cutter, passes, speeds, holding tabs and G-code dialect | `examples/cad-cam/milling.json` |
| `sheet-nest-spec` | Sheet size and count, kerf, edge margin and allowed rotations | `examples/cad-cam/nesting.json` |
| `fff-support-estimate` | Overhang threshold, supports, nozzle, layers, infill and filament, then the estimate | `examples/cad-cam/print-support.json` |
| `snap-fit-enclosure-spec` | Snap-fit arms, circuit board standoffs and living hinges | `examples/cad-cam/enclosure.json` |

Every field is required. A nullable field is null when it was not measured or does not
apply. Every record may also carry `extensions`, a list of namespaced payload files as in
the Model3D records. `validate` checks those files but does not interpret them.

## Units and axes

- A field name ends in its unit: `_mm`, `_deg`, `_mm_min` (millimeters per minute),
  `_mm_s`, `_rpm`, `_g_cm3`, `_g` or `_s`. A `_fraction` and `yield_strain` have no unit.
- Every record repeats its units, axes and reference surfaces in `conventions`. A record
  with a missing or different block is refused, so convert first.
- These are shop dimensions in millimeters and degrees. The OpenCAD records and all meshes
  use meters and radians: multiply millimeters by 0.001.
- Milling and nesting use the `right-handed-z-up` basis of
  `model3d_coordinates.conversion_matrix`. The spindle points along Z, and a sheet lies in
  the XY plane with its corner at the origin.
- The mesh of a print record keeps the canonical `+Y` up axes and meters. It is printed in
  the `+Y` direction.

## Milling

- `step_over_fraction` is above 0 and at most 0.9 of the cutter diameter.
- `safe_z_mm` is a height in work coordinates, not a distance above the stock. It must be
  above the top of `stock_bounds_mm`, because the machine moves sideways at that height.
- A holding tab of `tab_width_mm` is the material that stays. The cutter is round, so it
  has to stay up for that length plus its own diameter. A tab cannot be thicker than the
  stock.
- The outlines and their depths are not part of this record.

## Sheet nesting

- `kerf_mm` is the full width of the cut. The center of the cut runs half a kerf outside a
  part's outline and half a kerf inside its holes. Zero means no compensation.
- `edge_margin_mm` runs from the sheet edge to the nearest removed material. A part
  therefore stays one margin and one kerf away from the edge, and a sheet without room for
  that is refused.
- Rotations are either a list in `rotation_angles_deg` or a `rotation_step_deg` that allows
  0 and every multiple below 360. The other one is null. A step is at least 0.1 degrees.

## Print supports and estimates

- `overhang_threshold_deg` follows the OpenCAD tolerance report: a vertical wall is 0 and a
  flat ceiling is 90. A face with the outward unit normal `n` needs support when
  `-n.y > sin(threshold)`. Some slicers count from the ceiling instead, so their 30 is 60
  here.
- `support_z_gap_mm` is the air gap that lets a support break away.
- A layer cannot be higher than the nozzle is wide.
- `estimate` is null in a request. A finished estimate names the `mesh` it belongs to and
  covers the part and its supports together. `mass_g` is null exactly when
  `filament_density_g_cm3` is, and `estimated_print_time_s` exactly when
  `print_speed_mm_s` is. The mass must follow from the filament length, diameter and
  density within one percent.
- `infill_fraction` covers the inside of the part. The record does not describe solid walls.

## Snap-fit enclosures

A record holds one or more joints in three lists. A joint ID is unique in the whole record.

- **Snap fits:** the arm bends by `undercut_mm` while the parts slide together. Both angles
  are measured from the length of the arm, so a small insertion angle goes in easily and a
  retention angle of 90 does not release. The arm may get thinner toward its free end but
  not thicker. `yield_strain` is required, because the bending strain cannot be judged
  without it. Validation does not compute that strain.
- **Standoffs:** the hole is narrower than the post. A counterbore is wider than the hole,
  narrower than the post and shallower than the hole. Ribs must fit side by side around the
  post.
- **Living hinges:** `kerf_mm` is the width of one slot. Rows must not touch, a slot must
  fit in the pattern, and there must be room for two rows.

The record does not say where a joint sits on the enclosure.

A valid record is a consistent claim. It does not prove that a part can be made, that a
machine is safe to run or that an estimate is right.
