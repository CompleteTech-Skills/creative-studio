# Lens distortion, squeeze and lateral chromatic aberration

`scripts/camera3d_lens_fx.py` puts a measured or designed lens onto a clean
render, or takes it off again. It works on finished pixels after rendering and
does not change the Camera3D optics, which stay the owner of focal length, gate
and depth of field. It does not calibrate a lens from chart photographs. Bloom,
glare, vignette and grain belong to the cinematic effect stack.

## Profile

A `lens-distortion-profile` is a strict v1 record that does not depend on image
size. Its schema is `profiles/lens-distortion-profile.schema.json`.

| Field | Meaning |
| --- | --- |
| `calibration` | Where the coefficients were measured, or null when they were not measured |
| `focal_length_widths` | Focal length divided by the width of the unsqueezed view |
| `center` | Optical center in UV; (0, 0) is the top-left corner of the frame |
| `anamorphic_ratio` | Horizontal squeeze of the lens, such as 1.33 or 2; 1 is spherical |
| `k1`, `k2`, `k3` | Radial terms; a negative `k1` is barrel, a positive one is pincushion |
| `p1`, `p2` | Tangential terms, with y pointing down |
| `scale_r`, `scale_g`, `scale_b` | Size of each channel's image about the optical center |

The terms and their order are OpenCV's. For a calibration of the sensor raster
with pixel-center coordinates, use `focal_length_widths = fx / width`,
`anamorphic_ratio = fy / fx` and
`center = ((cx + 0.5) / width, (cy + 0.5) / height)`. For a Camera3D camera with
no crop or overscan, `focal_length_widths` is
`focal_length_mm / (sensor_width_mm * anamorphic_ratio)`.

An optional `extensions` list names further payloads, as in the Model3D records.
Coefficients that fold the image over itself inside the frame are rejected with
`LENS_FOLD`, because no unique source exists there.

`examples/camera3d/mild-barrel.lens.json` and
`examples/camera3d/anamorphic-2x.lens.json` are illustrative. They were not
measured from a lens, so their `calibration` is null.

## Pixels

```bash
python scripts/camera3d_lens_fx.py validate --profile examples/camera3d/mild-barrel.lens.json
python scripts/camera3d_lens_fx.py apply --profile examples/camera3d/mild-barrel.lens.json \
  --input render.png --output render-lens.png
```

`apply` reads one sRGB PNG, JPEG or WebP image of at most 4096 x 2304 pixels in
total, resamples it in linear light and writes a new 8-bit PNG. It never replaces
a file. `--direction undistort` removes the lens instead.

From Python, `apply_lens` takes scene-linear RGB or premultiplied RGBA float
arrays, including values above 1. Run it before the view transform and any grade.
`warp_grid` returns the UV shift of every pixel. Sampling is bilinear, and
anything outside the source is black and clear. With RGBA input, alpha is the
largest coverage of the three channels, so color fringes are not cut off.

Input and output are the same sensor raster by default. In that raster a pixel is
`anamorphic_ratio` times as wide as it is tall, which is what a Camera3D render
with that `pixel_aspect` produces. For a render with square pixels, add
`--squeeze`: `distort` then writes a raster narrower by the ratio, and
`undistort` widens a squeezed raster back to square pixels.

## Blender node

```bash
python scripts/camera3d_lens_fx.py blender --profile examples/camera3d/mild-barrel.lens.json \
  --width 1920 --height 1080
```

This prints the nearest settings for Blender's Lens Distortion compositor node.
Place the node on scene-linear pixels, before the view transform. The node is an
approximation, so prefer `apply` when a real lens has to match:

- It has one radial term, and its radius follows the frame edges rather than
  square pixels. The value is matched at the frame corner. `maximum_error_uv` is
  the largest remaining distance, in fractions of the frame.
- It also magnifies the image. Scale its output by `scale_after` to undo that.
- **A positive node value is barrel**, the opposite sign of `k1`.
- It smears red and blue instead of moving them. The average shift is matched.

The export rejects an off-center lens, tangential terms, a `scale_g` other than 1
and a red image larger than green or blue, because the node cannot show them. It
also rejects fits beyond a distortion of 0.25 or a dispersion of 0.05, which crop
or uncover too much of a tightly framed shot.

The node's behavior was measured in Blender 4.5.3. The export itself does not
start Blender.
