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

## Panel artwork

`scripts/packaging_artwork.py` takes the generated spec (including after a
JSON round trip) and a mapping from panel IDs to Pillow images. Run this
example with `scripts` on the Python import path and two supplied images.

```python
from math import pi
from PIL import Image
from packaging_artwork import compose_artwork, rotation_for_up
from packaging_dieline import build_fefco_0201_spec

spec = build_fefco_0201_spec(.200, .120, .100, .003, bleed_m=.003)
lid = 'back_top_flap'
angles = {'right': -pi/2, 'back': -pi/2, lid: -pi/2}
turn = rotation_for_up(spec, lid, angles, (0, -1, 0))
with Image.open('front.png') as front, Image.open('lid.png') as top:
    outside = compose_artwork(spec, {'front': front, lid: top},
                              rotations={lid: turn}, pixels_per_m=4000)
    inside = compose_artwork(spec, {'front': front}, side='inside',
                             rotations={'front': 90}, pixels_per_m=4000)
outside.save('outside.png')
inside.save('inside.png')
```

Each call returns one RGBA sheet. Both sides use the outside view of the
same blank, with x right and y down. Supply images as they should read from
the printed side. Rotations are clockwise 0 (default), 90, 180 or 270 degrees
as seen from that side. Inside artwork is mirrored horizontally within its
own panel after rotation. The compositor fits the rotated image to the
panel bounds with nearest-neighbor sampling and clips it to the panel,
including the tapered tab. Omitted panels remain transparent.

To choose a turn from a fold, pass `rotation_for_up` the same `side`, signed
radians about the directed hinges and the desired world-space up vector.
It uses `packaging_fold3d.evaluate_panels` to follow the parent chain and
rejects directions that no quarter turn can reach. The flat sheet's outside
faces +Y. With this dieline's hinge directions, negative angles on the
right wall, back wall and top flap keep the outside print facing outward.
The unrotated lid artwork then points toward +Y, so the example turns it
180° to point toward -Y.

The top-left sheet corner in meters is `(-bleed_m, -bleed_m)`. By default
the margin comes from the spec. A `bleed_m` override changes both the margin
and the bleed distance. Each padded dimension rounds up to whole pixels.
Pixel centers on shared scores belong to the panel on the right or below.
For each pixel center outside the blank and within the bleed distance, the
compositor finds the closest point on the nearest cut. Panel ID order breaks
ties between panels. It copies RGBA from the pixel in that panel whose center
is closest to the cut point. Creases never supply bleed. Blank and transparent
panels keep their space.

Each input is limited to 2,000,000 pixels and each sheet to 32,000,000.
The maximum side is 16,384 pixels for either. Choose a scale that samples
every panel. Unknown panel IDs, invalid turns and oversized images raise
`ValueError` before raster allocation.

## CLI

```bash
python scripts/packaging_dieline.py \
  --length-m 0.200 --width-m 0.120 --height-m 0.100 --caliper-m 0.003 \
  --unit mm --svg box.svg --spec box.json
```
