# Inspecting silent video frames before encoding

`silent_video_stills.py` creates a real poster PNG and a labeled thumbnail
sheet from an admitted `silent_video` source. It reads the source frame files;
the images are not placeholders and it does not invoke a renderer or encode a
movie. The source must already satisfy the format, dimensions, ordering, and
frame inventory rules in [Explicit silent video exports](silent-video.md).

## Python API

```python
from silent_video import build_source
from silent_video_stills import generate_stills

source = build_source(
    "render-frames",
    ["000000.png", "000001.png", "000002.png"],
    fps={"numerator": 30000, "denominator": 1001},
)
result = generate_stills(
    source,
    "render-frames",
    "frame-inspection",
    poster_index=0,
    shot_boundary_indices=(0, 2),
    max_sheet_frames=120,
)
```

`generate_stills(source, root, destination, *, poster_index=0,
shot_boundary_indices=(), max_sheet_frames=120)` validates indices and the
sheet bound before allocating the sheet. The destination must be a fresh
directory. The poster and sheet preserve source aspect ratio; sheet thumbnails
carry their zero-based source frame indices and exact rational presentation
times derived from the source FPS. The poster index and optional shot-boundary
indices select source frames directly. Each consumed frame is re-read through
the silent-video checked reader and must still match its admitted byte length
and SHA-256, so a changed or swapped frame fails rather than silently changing
the inspection output.

## Command line

Save a `silent-frame-source` JSON document created with `build_source`, then
run:

```bash
python scripts/silent_video_stills.py \
  --source source.json \
  --root render-frames \
  --destination frame-inspection \
  --poster-index 0 \
  --shot-boundary-indices 0,24,48 \
  --max-sheet-frames 120
```

`--shot-boundary-indices` is optional and accepts comma-separated zero-based
frame indices. Invalid or duplicate indices, stale source bytes, and a sheet
request over the configured bound are errors. On success the command writes
the poster PNG and thumbnail sheet into the new destination, then prints a
JSON result describing their source indices and timing to standard output.

This is a pre-encode inspection aid. It does not render frames, make a movie,
handle audio, change the existing production CLI, or alter review status.
Creating these files is technical output only; it is not visual review,
artistic approval, or evidence that a production render is correct.
