# Slotted box dieline (`fefco_0201`)

`scripts/packaging_dieline.py` builds a flat `fefco_0201` (regular slotted
container) dieline from interior dimensions (`length_m`, `width_m`, `height_m`)
and board thickness (`caliper_m`), all in meters. It validates the flat layout
with `packaging_planar.validate_layout` and emits both a JSON-serializable
`packaging-dieline-spec` record and a deterministic physical-size SVG.

## Allowances and assumptions

- **Wall strip (score-to-score widths):** each panel adds one board caliper to
  its interior span (`front`/`back`: `length_m + caliper_m`; `right`/`left`:
  `width_m + caliper_m`).
- **Body height (score-to-score):** `height_m + 2 * caliper_m`.
- **Flap length:** all eight flaps use `(width_m + caliper_m) / 2`, so outer
  flaps meet at the centerline when folded.
- **Inner flap clearance:** `fefco_0201` requires `length_m >= width_m` so
  opposing inner flaps keep a non-negative tip clearance of `length_m - width_m`.
- **Slots:** default `slot_width_m` is `2 * caliper_m`. Each flap is inset by
  `slot_width_m / 2` on both sides so every glued corner forms a full
  `slot_width_m` slot.
- **Glue (seam) tab:** attached to the left of `front`. Default
  `glue_tab_width_m` is `max(3 * caliper_m, min(0.035, 0.5 * width_m))`, with
  top/bottom vertical taper `glue_tab_taper_m = min(2 * caliper_m, 0.25 * body_height_m)`.
- **Bleed:** default `bleed_m` is `0.003` m (3 mm). Passing `0` keeps the
  `BLEED` group empty.
- **Refused dimensions:** non-positive or non-finite inputs, booleans,
  `width_m > length_m`, any slot width that leaves zero or negative flap width
  on length or width panels, negative bleed, and glue tab tapers that leave no
  usable outer edge height are rejected with `ValueError`.

## SVG layers

`render_svg(spec, unit='mm')` supports `mm`, `cm`, `in`, and `m`. Output uses
physical `width`/`height` attributes, a matching `viewBox`, and four separate
`<g>` groups in fixed order:

- `BLEED`: outer bleed rectangle (empty when `bleed_m == 0`).
- `CREASE`: dashed score lines (4 vertical wall folds + 8 flap folds).
- `PERF`: empty perforation group for standard `fefco_0201`.
- `CUT`: solid outer die-cut contour with no duplicate or overlapping strokes.

All geometry in the spec record stays in meters with y-down sheet coordinates.
`panel_tree` mirrors the `vertices`/`parent`/`hinge` structure used by
`packaging_fold3d`, but this module does not run 3D fold kinematics. No
packaging JSON schema file exists on `main` yet; pending schema files, other
carton presets, and 3D folding remain untouched.

## CLI

```bash
python scripts/packaging_dieline.py \
  --length-m 0.200 --width-m 0.120 --height-m 0.100 --caliper-m 0.003 \
  --unit mm --svg box.svg --spec box.json
```
