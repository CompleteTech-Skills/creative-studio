# 2D outline inbetweens

[`vfx2d_inbetween.py`](../scripts/vfx2d_inbetween.py) draws the frames between two transparent key drawings. It blends the two outlines instead of the two pictures, so the character stays one solid shape where a cross-dissolve shows two faint ones. Use it to bring a row of 4 to 6 key drawings closer to 24 frames per second.

Only Pillow is required; NumPy is not used.

## Draw frames between two keys

```bash
python scripts/vfx2d_inbetween.py --first jump-02.png --second jump-03.png \
  --count 3 --output work/jump-02-to-03
```

This writes `inbetween-01.png` to `inbetween-03.png` at a quarter, half and three quarters of the way. The keys themselves are not copied. The output must be a new folder, and it appears complete or not at all. The command prints a JSON report with each frame's position `t`, its silhouette area and any warnings; errors go to stderr as JSON with exit code 1.

| Option | Default | Effect |
| --- | --- | --- |
| `--count` | 1 | Evenly spaced frames, 1 to 64. |
| `--alpha-threshold` | 16 | Fainter pixels do not count as part of the drawing. Lower it to keep a soft glow or shadow, raise it to ignore speckle. |
| `--no-align-centroids` | off | Blends the outlines where they stand. Only for drawings that overlap; the default also handles drawings that travel. |

From Python, `inbetween(first, second, t)` returns one RGBA image. For several frames, measure once:

```python
tween = Inbetweener(first, second)
frames = [tween.frame(step / 6)[0] for step in range(1, 6)]
```

## What a frame guarantees

- **Ends:** `t = 0` and `t = 1` return the key drawings exactly. Between them the canvas size stays the same.
- **Outline:** both drawings are measured from their centroids, blended there, and placed on the straight line between the two centroids. A drawing that moves without changing keeps its area.
- **Area:** when two outlines have little in common, their blend can shrink to nothing. The outline is then widened to about 95% of the smaller drawing's area. The report marks these frames with `area_floor_applied` and adds a warning.
- **Edges:** antialiased drawings get antialiased edges. If both drawings have only fully opaque and fully clear pixels, so does the result.
- **Repeatable:** the same files give the same bytes with the same Pillow version.

## What it cannot do

- **Details inside the outline cross-dissolve.** Colors move and stretch with the whole drawing, not with each part. An eye that shifts relative to the body looks doubled halfway.
- **A limb that moves further than its own width shrinks** halfway instead of swinging. Cut it out as its own layer and rotate it, or draw another key.
- **The path is straight.** Arcs, overshoot and easing come from the keys and from the `t` values you choose.
- **Fully opaque drawings have no outline** and only dissolve, with a warning.

It does not replace hand-drawn acting keys. Review the frames in motion; a finished command says nothing about how the movement looks.

Each drawing is limited to 2,000,000 pixels and 64 MiB, and each distance field to 4,000,000 pixels. Input must be a single-frame PNG or WebP. Two 192×208 frames take about 0.2 seconds to measure and 0.02 seconds for each frame; two large 1400×1400 drawings take about 8 seconds and 300 MB.
