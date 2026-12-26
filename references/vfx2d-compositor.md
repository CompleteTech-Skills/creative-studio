# 2D shadow, rim light and glow

[`vfx2d_compositor.py`](../scripts/vfx2d_compositor.py) helps a transparent character sit in a painted scene. It can put a soft shadow on the ground, light the edges that face a light, and let eyes or props glow. Use any one of the three or all together.

Only Pillow is required; NumPy is not used.

## Light a drawing

```bash
python scripts/vfx2d_compositor.py --input idle.png --shadow ellipse --rim-azimuth 45 \
  --glow-mask eyes.png --padding 24 --output work/idle-lit
```

This writes `composite.png`, still transparent, and `composite.json`, which records the settings, the warnings and the SHA-256 of each file. The inputs are never changed. The output must be a new folder, and it appears complete or not at all. The command prints the same record; errors go to stderr as JSON with exit code 1, or as a usage message with exit code 2.

The rim light is drawn first, on the drawing alone. The shadow goes underneath, and the glow on top of both.

| Option | Default | Effect |
| --- | --- | --- |
| `--shadow` | off | `ellipse`: a contact shadow under the middle of the drawing's mass. `projected`: the silhouette laid on the ground. |
| `--shadow-color`, `--shadow-opacity`, `--shadow-blur` | `#000000`, 0.35, 3 | Color, opacity from 0 to 1, and softness from 0 to 64 pixels. |
| `--shadow-flatness` | 0.25 | Height of the ellipse as a share of its width, or of the silhouette as a share of its height, 0.05 to 1. A negative value lets a projected shadow fall toward the viewer. |
| `--shadow-lean` | 0.5 | Projected only: pixels to the right for each pixel of height, -4 to 4. |
| `--shadow-ground` | lowest row | Y of the ground. By default the lower edge of the lowest row with alpha 16 or more. Give a larger Y for a character in the air. |
| `--rim-azimuth` | off | Where the light stands in the picture, in degrees: 0 right, 90 above, 180 left, 270 below. |
| `--rim-thickness`, `--rim-color`, `--rim-strength` | 3, `#ffffff`, 0.8 | Width of the band from 0.5 to 64 pixels, its color, and strength from 0 to 1. |
| `--glow-mask` | off | An image of the same size as the drawing, bright and opaque where it glows. |
| `--glow-radius`, `--glow-color`, `--glow-strength` | 6, the drawing's own colors, 1 | Standard deviation of the blur from 0.5 to 64 pixels, color, and strength from 0 to 4. Below 1, strength scales the blurred light linearly. At 2, the light is screened on twice. |
| `--padding` | 0 | Clear pixels added on every side, 0 to 1024. |

Write a negative number with an equals sign, as in `--shadow-lean=-0.4`. The shadow and the rim light do not know of each other: a light from the right needs a shadow that leans left.

The canvas keeps its original size by default. If a shadow or glow does not fit, the command stops and reports the minimum `--padding` it needs. For an animation, use the largest padding required by any frame and the same `--shadow-ground` throughout. Light each frame on its own so neighboring frames cannot shade each other.

From Python, `composite(image, shadow={}, rim={'azimuth_deg': 45}, glow={'mask': mask}, padding=24)` returns the image and the record without the file hashes. Leave out a pass, or give `None`, to skip it. The keys are the arguments of `drop_shadow`, `rim_light` and `cel_glow`, which are described there.

## What the result guarantees

- **The rim stays inside.** The rim light changes no alpha value and lights nothing outside the drawing.
- **Only the facing edge.** A pixel is lit if the drawing ends toward the light within the thickness, and ends there sooner than on the other side. When light crosses a limb thinner than the band, only the half facing the light can be lit. Edges of gaps, such as between an arm and the body, count too. The canvas edge also counts as an outline. A bust cut off at the bottom gets a rim along that cut when the light comes from below.
- **No clipped colors.** Rim light and glow are screened on: they only brighten, and approach full brightness without being cut off.
- **Pixel art keeps whole pixels.** If the drawing has only fully opaque and fully clear pixels, each pixel is either lit or not. Shadow and glow stay soft.
- **Repeatable:** the same files and settings give the same bytes with the same Pillow build.

## What it cannot do

- **It sees only the outline.** An arm drawn in front of the body on the same layer gets no rim. Light the layers one by one and stack them.
- **Light across a one-pixel line gives no rim.** Both sides end at the same distance. Light along the line can brighten the end facing the light. The record warns if the rim lights no pixels.
- **Glow is only an estimate of light.** A transparent image cannot add light to what is behind it. Past the outline the glow is a color with a soft alpha: right over dark scenes, but over a bright one it tints instead of brightening.
- **Black does not glow.** Without `--glow-color` the light has the drawing's own colors, so a black pupil gives none.
- **The ground is flat.** Shadows do not bend over steps, walls or other characters.

Inputs are single-frame PNG or WebP files up to 64 MiB; 16-bit grayscale is refused. The drawing, the mask and the canvas are limited to 2,000,000 pixels each, and the area one effect covers to 4,000,000. A 192×208 sprite takes a few hundredths of a second. On a 1400×1400 drawing a 3-pixel rim takes about 0.2 seconds and a 64-pixel one about 4.

Look at the result over the real background; a finished command says nothing about how it looks.
