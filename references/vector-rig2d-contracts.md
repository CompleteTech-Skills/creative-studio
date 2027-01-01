# 2D vector rig contracts

Three strict, versioned records describe vector artwork that stays vector: a puppet of cubic
Bezier paths on a bone hierarchy, a Lottie export profile and a pack of 9-slice UI frames.
The validator checks records only. Separate tools bind SVG artwork, evaluate bone transforms,
bake rest poses, interpolate shape keys and pack nine-slice frames. They do not export Lottie.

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
`validate` then reports `shape_key_vertices_match: false`. The morph interpolator aligns
unequal outlines by merging normalized arc-length breakpoints and splitting cubic segments
with De Casteljau. It keeps open endpoints and the closed seam, accounts for zero-length
segments, and checks the existing vertex budget before expanding an outline.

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

## Binding SVG artwork

With `scripts` on the Python path and `requirements-delivery.txt` installed:

```python
from vector_rig2d_bind import bind_svg, evaluate_outlines

rig = bind_svg(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
               b'<g id="bar" transform-origin="4 8">'
               b'<rect x="3" y="7" width="12" height="2"/></g></svg>', rig_id='lever')
bar = next(b['id'] for b in rig['bones'] if b['svg_id'] == 'bar')
outlines = evaluate_outlines(rig, {bar: {'rotation': 30, 'scale': [1.25, 1]}})
```

`bind_svg` takes SVG bytes and returns a validated rig, ready to serialize as JSON for
`validate` or `bake-multidpi`. Optional `source_path` records a portable relative SVG path
with its byte count and hash; the binder never opens that path. The rig uses the view box,
not CSS pixel dimensions. It keeps visible layers in paint order and assigns numbered bone
and path IDs separately from original `svg_id` values. Top-level shapes and shapes with
transforms or explicit origins get their own bones so strokes transform with their geometry.
The [SVG reader](vector-svg.md) resolves inheritance, converts quadratics exactly and uses
its usual cubic approximation for arcs. The binder refuses unsupported visible features,
non-centered or non-meet aspect settings, root or group opacity other than 1, and element
opacity other than 1 over both fill and stroke. Individual paint opacities are supported.

For reviewed decomposition pivots, pass `decomposition_pivots={svg_id: [x, y]}` in source
pixel coordinates. Existing visible top-level layer IDs remain valid keys. A key may also
name a visible nested SVG group by its `id`; that ID must identify exactly one visible
element in the document. Missing, hidden or repeated IDs are errors. Supply the same
`width`, `height` or `dpi` options as the decomposition. The binder maps each point through
the inverse viewport and the target's full ancestor and local rest transforms into the
target group's own space. Pivot entries take precedence over that group's `transform-origin`;
other bones keep their existing pivot behavior. The binder does not match components by
name or change review status. Without a reviewed pivot, each bone uses its explicit
`transform-origin`, including zero, or the center of the local geometric bounds of its
descendant curves, excluding stroke width.

For example, to put a reviewed wrist pivot on a nested group, give that group a unique ID
such as `wrist`, then pass its source-image pixel point along with the decomposition's image
dimensions:

```python
rig = bind_svg(svg_bytes,
               decomposition_pivots={'wrist': [184, 92]}, width=320, height=180)
```

The point is still in the full source image's pixel coordinates even when the group is
inside a translated, rotated or scaled arm group. Its resulting bone pivot is stored in the
wrist group's local SVG units.

An empty group or move-only path with an explicit origin or decomposition pivot creates a
bone without a path. The binder keeps its ancestors, but the anchor does not contribute to
their bounds. Give each ancestor without geometry its own pivot or binding fails. Branches
without geometry or anchors are skipped. The rig still needs at least one path.

`evaluate_outlines` returns new outlines keyed by path ID in world SVG units. It applies
explicit `translation`, `rotation` and `scale` values in [clip order](vector-clip2d-contracts.md#pose)
to points and both handles, without sampling animation, changing the rig or drawing pixels.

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
are not applied to the rest pose. The example `mascot.rig.json` is for validation,
not baking: its strokes use `uniform` and `fixed` widths.

With `requirements-delivery.txt` installed, supply a compatible rig and an
**existing** directory. The command prints the saved manifest under `manifest`.

```sh
python scripts/vector_rig2d.py bake-multidpi --rig RIG.json --scales 1,2,4 --destination SHEETS
```

## Packing a nine-slice frame

Use a PNG or whole-pixel SVG and a **new** destination under an existing parent.
The packer needs exclusive directory publication. It never reuses an existing
directory, even an empty one.

```sh
python scripts/vector_rig2d.py pack-nineslice --input FRAME.png --destination PACK
python scripts/vector_rig2d.py pack-nineslice --input examples/vector-rig2d/dialogue-frame.svg --margins 16,16,16,16 --destination DIALOGUE
```

Omit `--margins` to detect a unique longest interior run of identical columns
and rows. For a uniform or ambiguous frame, give left, top, right and bottom
in whole pixels, leaving at least one interior pixel on each axis. Content
padding defaults to those margins. The pack contains `frame.png`, `frame.9.png`,
two stretched previews and `metadata.json` for CSS, Godot 4 and Android.
The command prints the saved metadata under `metadata`.
