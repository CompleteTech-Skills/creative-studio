# Trace an approved decomposition to SVG

`vector_trace_decomposition.py` traces current, reviewed decomposition components as separate SVG
paths. It reads the checked package and component assets, places each crop back on the original
source canvas, and keeps the component draw order and identifiers. Crops are never manually
expanded by the artist.

```sh
python scripts/vector_trace_decomposition.py \
  --run-dir output/character-decomposition \
  --output output/character-contours.svg \
  --epsilon-px 0.5
```

The output path must be new. `--epsilon-px` controls the contour simplification tolerance in source
pixels; zero retains the full pixel-edge contour. Output is reparsed by the hardened `vector_svg`
reader before the SVG is published. The tracing limits include a bound on the aggregate full-canvas
mask pixels, so very large canvases or component counts can be refused before masks are allocated.

Only a decomposition whose package passes current validation and whose review is approved can be
traced. Stale package or asset hashes, failed validation, pending approval, or rejected components
are refused. The SVG path IDs encode the component IDs reversibly using the identifier rules in
`vector_svg_trace`; output paths follow component `z_index` order.

Tracing uses binary alpha membership. Alpha values at or above 128 are inside; lower values are
outside. Fractional edge coverage is therefore not preserved, and very fine or low-opacity details
may be dropped or expanded at the threshold. Inspect the traced contours against the source before
using them for cutting, plotting, or other production work. A successful parse and numerical contour
check do not establish artistic approval.
