# 2D vector rig contracts

Three strict, versioned records describe vector artwork that stays vector: a puppet of cubic
Bezier paths on a bone hierarchy, a Lottie export profile and a pack of 9-slice UI frames.
This foundation validates them. It does not parse an SVG, move a bone, morph a path, write a
Lottie file or draw a pixel.

```sh
python scripts/vector_rig2d.py capabilities
python scripts/vector_rig2d.py validate --file examples/vector-rig2d/mascot.rig.json
```

`capabilities` needs only the Python standard library. `validate` also needs `jsonschema`,
from `requirements-delivery.txt` or `requirements-rig.txt`. No numeric, image or 3D package is
used. `validate` checks one document on its own and reads none of the files it names, so it
reports `payloads_verified: false`. Failures print a JSON error to stderr and exit with
status 2. An error points at the problem with a JSON pointer and does not repeat unknown field
names, repeated keys, rejected values or the local path.

Definitions live in `scripts/vector_rig2d_contracts.py`. `python scripts/generate_schemas.py`
writes `profiles/vector-puppet-rig.schema.json`, `profiles/lottie-export-profile.schema.json`
and `profiles/nine-slice-ui-pack.schema.json`, and CI runs it with `--check`. Every record may
carry `extensions`, a list of namespaced payload files as in the Model3D records. Every other
field is required.

## `vector-puppet-rig`

All positions are SVG user units, X right and Y down. `view_box` is the SVG
`[min-x, min-y, width, height]`. `source` is the SVG file the rig was made from, or null.

### Bones

A bone is one SVG group. Bones may come in any order, but their parents may not form a cycle.

| Field | Meaning |
| --- | --- |
| `parent` | Another bone ID, or null. Several bones may have no parent. |
| `svg_id` | The `id` of the SVG element, or null. |
| `matrix` | The group's `transform` as SVG `[a, b, c, d, e, f]`, from this bone's space to its parent's. |
| `pivot` | The point that the bone turns and scales about, in this bone's own space. |
| `pivot_source` | `authored`, `svg-attribute`, `decomposition` or `bounds-center`. The last one is a guess that a person should check. |

A pose `P` acts about the pivot, inside the rest matrix, so the world matrix of a bone is
`parent world x matrix x translate(pivot) x P x translate(-pivot)`. Without a pose this is
exactly the SVG's own transform. A matrix that flattens its artwork is rejected.

### Paths

`paths` run from back to front. Each belongs to one bone, and its points are in that bone's
space. `outline` lists one or more subpaths, each with `closed` and at least two `vertices`.

- Each vertex has a `point`, a `handle_in` and a `handle_out`. All three are absolute points;
  Lottie stores handles relative to their vertex. A segment is the cubic Bezier `point`,
  `handle_out`, next `handle_in`, next `point`. A handle equal to its point is retracted, so
  two retracted handles make a straight line.
- `mode` is `corner` or `smooth`. A smooth vertex has two handles on one straight line, on
  opposite sides of its point, within about half a degree. Their lengths may differ.
- The first `handle_in` and the last `handle_out` of an open subpath shape nothing. They must
  equal their point, and both end vertices are corners.

`fill` and `stroke` are solid colors, or null for none. `width_mode` says what changes the
width of a stroke:

| `width_mode` | Width on the canvas |
| --- | --- |
| `transform` | The world matrix applies to the stroke itself, as in plain SVG. Uneven scaling makes it uneven. |
| `uniform` | `width` times the square root of the world matrix's absolute determinant. |
| `fixed` | `width`, whatever the bones do. |

All three grow with the output resolution: at `@2x` every stroke is twice as many pixels wide.

### Shape keys

A shape key moves one or more paths toward a target outline. A target has absolute points too,
and as many subpaths as its path, open and closed in the same order. Vertex counts may differ;
`validate` then reports `shape_key_vertices_match: false`, and a morph has to split segments
before it can blend.

### Omitted features

`omitted_features` lists what the SVG had and this record cannot hold, such as a gradient,
mask or filter, with the SVG element's `id` or null. A binder uses `unsupported-feature` for
visible or styling SVG content outside the named categories, such as `foreignObject`, so the
record still signals an omission to a profile's `reject` policy. An empty list claims that
nothing was left out.

## `lottie-export-profile`

| Field | Meaning |
| --- | --- |
| `fps` | A rational rate from 0.001 to 1000. |
| `width`, `height` | The composition in whole pixels. The `view_box` scales evenly to fit and is centered. |
| `layer_mapping.mode` | `per-bone` makes one shape layer per bone. `per-path` makes one per path, under an empty layer per bone, and keeps any draw order. |
| `layer_mapping.names` | Layer names for players to look up, by path ID in `per-path` mode and by bone ID in `per-bone` mode. Other layers use their rig ID. |
| `easing_modes` | Which of `hold`, `linear` and `cubic-bezier` the export may contain. |
| `unsupported_features` | Always `reject`. |

`reject` means that an exporter stops, instead of approximating, when the rig lists an omitted
feature, a clip needs an easing mode that is not listed, `per-bone` would change the draw
order, or a stroke cannot keep its width mode. The profile does not name a rig, so `validate`
cannot check any of that or the mapped IDs, and reports `rig_checked: false`.

## `nine-slice-ui-pack`

Sizes are whole pixels at 1x.

- `margins` are the fixed borders, measured inward from each edge. The band between two
  opposite margins stretches, so they must leave at least one pixel of it.
- `padding` is where content starts, measured the same way. It is independent of the margins
  and must leave at least one pixel for content.
- `scales` are the target resolutions, from 0.25 to 16 in steps of 0.25. Each is listed once.

The size, margins and padding must be whole pixels at every scale, because a border that ends
inside a pixel would blur or shift its corner. A 15-pixel margin therefore cannot be used at
1.5x. A scaled frame has at most 16,384 pixels per side and 67,108,864 in all.

## Rest-pose multi-DPI baking

`vector_multidpi_bake.bake_multidpi(rig, scales, destination)` validates a rig
and renders its rest pose independently at each distinct integer scale from 1
through 16. Pass a decoded rig object and an existing destination directory.
It creates one `sheet@Nx.png` per scale and `multidpi-manifest.json`; each sheet
has a single cell covering the complete view box. The 1x cell size is the view
box width and height rounded up to whole pixels. The view box fits centered
without distortion, and every cell dimension scales exactly with its tier.
The manifest records each sheet filename and its cell's pixel coordinates and
size. Existing files are not overwritten. The sum of sheet pixels and each
rasterizer canvas are checked against their limits before rendering.
All renders are staged in the destination before exclusive publication, which
requires hard-link support. If publication fails partway through, already
published files remain and may need manual removal before retrying.

The baker preserves path order, parent transforms, cubic handles, solid paint,
and `transform` strokes. It rejects omitted features, extensions and the
`uniform` and `fixed` stroke modes rather than approximating them. Shape keys
are not applied to the rest pose. This callable has no shared command-line
entry point; integration into the dispatcher remains separate.
