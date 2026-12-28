# 2D squash and stretch

[`vfx2d_squash.py`](../scripts/vfx2d_squash.py) squashes or stretches a transparent sprite around a ground pivot. It scales the height and width by reciprocal factors to preserve area and reports any change in ground contact. Use it for the crouch before a jump, the landing after it, or a breathing idle. A lattice of control points can also bend the drawing.

Only Pillow is required; NumPy is not used.

## Squash a sprite

```bash
python scripts/vfx2d_squash.py --input idle.png --squash-factor 0.8 --output work/crouch
```

This writes `sprite.png`, here 0.8 times as tall and 1 / 0.8 = 1.25 times as wide, and `squash.json`, which records the settings, the measurements below and the SHA-256 of the image. The input file is never changed. The output must be a new folder, and it appears complete or not at all. The command prints the same record. Errors go to stderr as JSON with exit code 1, or as a usage message with exit code 2.

The command holds the nearest existing output folder open while rendering and verifies both files before publishing. On Linux and macOS, if the output parent moves during the writes, the result stays with that parent. On local Windows drives, open handles prevent those moves. An empty `.vfx2d-*` staging folder can remain beside the output after publication or a write error.

| Option | Default | Effect |
| --- | --- | --- |
| `--squash-factor` | 1 | New height as a share of the old, 0.25 to 4. Below 1 squashes, above 1 stretches. |
| `--shear-x` | 0 | Leans the drawing: pixels to the right for each pixel above the pivot, -2 to 2. Write a negative number as `--shear-x=-0.2`. |
| `--pivot` | ground | The fixed point `X,Y` for the squash, lean and width correction. By default Y is the lower edge of the lowest row with alpha 16 or more, and X is the middle of the drawing's mass. The lattice can move the drawing at that point. |
| `--lattice` | none | A JSON file with control points, see below. |
| `--padding` | 0 | Clear pixels added on every side, 0 to 1024. |

The canvas keeps its size. If the changed drawing passes the size checks but extends beyond the canvas, the command reports how much padding would be needed. The padding and canvas limits still apply. Give all frames of one animation the same padding, so that they stay aligned, and the same `--pivot` if the pose changes between them.

## Python calls

- `squash_with_summary(image, 0.8, shear_x=0, pivot_xy=None, lattice=None, padding=0)` uses the command’s settings and returns the image and the record without file hashes. Positive shear moves the top right by the given amount per pixel above the pivot after scaling. If the drawing would be clipped, the call reports the padding needed.
- `squash(image, 0.8, shear_x=0, pivot_xy=(60, 80))` requires an RGBA image and an explicit pivot. It returns just the image, uses bilinear sampling and clips to the original canvas. Its shear adds `shear_x * (y - pivot_y)` to X using the original Y, so positive shear moves the top left.

## Bend it with a lattice

```json
{"schema_version": 1, "offsets": [
  [[14, 0], [14, 0], [14, 0]],
  [[-8, 0], [-8, 0], [-8, 0]],
  [[0, 0], [0, 0], [0, 0]]
]}
```

The JSON file must contain exactly one `schema_version` set to 1 and one `offsets` array. The file can be up to 64 KiB.

The points form an even grid over the bounds of all pixels with nonzero alpha, 2 to 16 rows from top to bottom and 2 to 16 points per row from left to right. Each pair moves its point right and down in pixels. The render mesh includes every control point and approximates the Catmull-Rom curves between them. This example sways the head to the right and the belly to the left. The bend comes first, then the width correction, squash and lean.

- A last row of `[0, 0]` offsets anchors the bottom of the nonzero-alpha bounds during the bend. A faint shadow below the feet can extend those bounds below the measured ground, which uses alpha 16 and up. In that case, the feet can still move.
- A bend can add or remove area. The width correction scales around the pivot to compensate, so it can move the bent points sideways. `width_factor` in the record is the total width multiplier applied after the bend.
- A lattice that folds the drawing over, or flattens a part of it, is refused.

## What the result guarantees

- **Area:** `area_px` lists it before and after, counting a half-transparent pixel as half. It stays within 2% unless `warnings` says otherwise.
- **Ground:** `baseline_y` lists the lowest row before and after, in the coordinates of the input. With the default pivot and no lattice it does not move, unless `warnings` says so.
- **Edges:** antialiased drawings keep antialiased edges without a dark fringe. If the drawing has only fully opaque and fully clear pixels, so does the result, and it gains no new colors.
- **Repeatable:** the same file and settings give the same bytes with the same Pillow build.

## What it cannot do

- **Pixel art loses thin lines.** Each new pixel copies one old pixel, so a one-pixel line can vanish or double, and a pointed foot can lose its tip when stretched. Touch up the result by hand, or draw the pose.
- **Everything bends together.** Eyes and markings are squashed with the body.
- **A bent drawing can cover itself**, for example when a tail curls past its own start. At each sample the more opaque part wins. Parts with equal opacity are drawn in order along the longer side of the original drawing, from left to right or top to bottom. The command warns when the measured area changes by more than 2%. It does not detect overlap separately, so a small overlap can go unreported.
- **It draws one pose.** Timing and easing come from the factors you choose for each frame.

Input is a single-frame PNG or WebP up to 64 MiB. The command rejects images that Pillow opens as 16-bit grayscale. The input, the padded canvas and the transformed drawing’s bounding box are limited to 2,000,000 pixels each. The box includes gaps between visible pixels and rounds outward to whole pixels. A lattice uses at most 32,768 mesh cells, with coarser cells where needed to fit that budget.

Review the result in motion; a finished command says nothing about how the movement looks.
