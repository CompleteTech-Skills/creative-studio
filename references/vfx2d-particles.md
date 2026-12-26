# 2D particle effect strips

[`vfx2d_particles.py`](../scripts/vfx2d_particles.py) draws small comic-style effects as transparent sprite strips, from a seed and without any asset pack. Lay them over or under a character: a dust puff at a landing foot, sparks at an impact, sparkles for a celebration.

Only Pillow is required; NumPy is not used.

## Draw a strip

```bash
python scripts/vfx2d_particles.py --effect dust_puff --seed 7 --cell 64x64 --frames 8 \
  --output work/landing-dust
```

This writes `strip.png`, one row of frames from left to right, and `strip.json`, which records the settings, the anchor, the Pillow version in `pillow` and the image hashes. The command publishes both files together into a new output folder. On Linux, macOS and local Windows drives, it pins the nearest existing output ancestor before rendering and creates missing folders inside that directory. On Linux and macOS, it checks that the ancestor still occupies its original path after rendering. If the opened output parent moves during the write on those systems, the strip is published inside that same parent. An empty `.vfx2d-*` staging folder can remain beside the output after publication or a write error. The command prints the same record. Errors go to stderr as JSON with exit code 1, or as a usage message with exit code 2.

| Effect | Looks like | Anchor |
| --- | --- | --- |
| `dust_puff` | Puffs rolling out to both sides along the ground | Ground contact, bottom center |
| `impact_sparks` | A star flash, then sparks flying out and dropping slightly | Point of impact, center |
| `magic_sparkles` | Four-pointed stars twinkling at different places and times | Center |
| `smoke_wisp` | A swaying column that rises and lets go of its source | Source, bottom center |
| `speed_lines` | Horizontal streaks passing from right to left | Center |

| Option | Default | Effect |
| --- | --- | --- |
| `--seed` | 0 | 0 to 9223372036854775807. Another seed gives another arrangement of the same effect. |
| `--cell` | 192x208 | Frame size, 32 to 1024 pixels per side. |
| `--frames` | 8 | 2 to 64, the clear last frame included. |
| `--palette` | per effect | 1 to 8 `#rrggbb` colors, light to dark, separated by commas. Quote the list in a shell. |

On a light background, pass a palette without white so the brightest sparkles and speed lines stay visible.

A whole strip is limited to 2,000,000 pixels, the largest image the other 2D tools read. From Python, `render_strip(effect, seed=0, cell=(192, 208), frames=8, palette=None)` returns the image and the record without the `image` hashes.

To place a strip, put the `anchor` pixel of each cell on the matching point of the character. The effect is fitted to the cell once for the whole strip. Speed lines stretch to the cell's proportions. The other effects keep their shape in wide or tall cells.

## What a strip guarantees

- **Clear borders:** nothing is drawn within about `margin` pixels of any cell border, so corners have alpha 0 and nothing is cut off or bleeds into the next frame.
- **Clean ending:** shapes shrink and the frame fades toward the end, and the last frame is completely clear. Every earlier frame shows something.
- **Clean transparency:** fully clear pixels are `(0, 0, 0, 0)`. Edge pixels keep their shape's own color, so there is no dark fringe.
- **Repeatable:** the same settings give the same `strip.png` bytes with the same Pillow build. Another build may compress the same picture differently, which leaves `pixels_sha256`, the hash of the decoded RGBA bytes, unchanged. Another Pillow version can also draw a slanted edge slightly differently, which changes both.

## What it does not do

- **No fluid simulation.** These are flat shapes on fixed paths. They do not react to a floor, wind or a character.
- **No looping.** Every effect plays once and ends clear.
- **No frame timing.** The record holds no frame rate; 8 frames at 12 to 24 per second suit most effects.
- **One direction for `speed_lines`:** they suit a character moving to the right. Mirror each frame for the other direction.

Review the effect in motion over the real character; a finished command says nothing about how it looks there.
