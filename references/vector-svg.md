# Layered SVG artwork

`scripts/vector_svg.py` reads a layered SVG from Inkscape, Illustrator or Figma and draws its
layers as transparent PNGs. It needs Python and Pillow, and nothing else.

```sh
python scripts/vector_svg.py inspect --file hero.svg
python scripts/vector_svg.py render --file hero.svg --output hero.png --width 1024
python scripts/vector_svg.py render --file hero.svg --output head.png --layer head --dpi 192
```

Both commands print JSON. Failures print a JSON error to stderr and exit with status 2. An error
gives the line in the SVG and never repeats a value or the local path. `render` never replaces an
existing file.

## Layers

Every top-level `<g>`, link or shape is one layer, in paint order. Groups inside a layer stay part
of it. Many exporters wrap a whole drawing in one group, which then is the only layer: remove that
group in the editor first.

| Field | Meaning |
| --- | --- |
| `id` | The SVG `id`, or `layer-N` for the Nth layer when it has none. Two layers may not share an `id`. |
| `svg_id`, `label` | The original `id` and the Inkscape layer name, or null. |
| `visible` | False when the layer has `display: none`. The composite leaves it out. `--layer` still draws it. |
| `matrix` | The layer's `transform` as SVG `[a, b, c, d, e, f]`, with `transform-origin` applied. |
| `transform_origin` | An explicit `transform-origin` in `viewBox` units, or null. |
| `shapes` | How many shapes the layer draws. |

Every render covers the whole document canvas, so separately drawn layers stack without offsets.
Repeat `--layer` to combine layers. They are painted in document order.

## Size

Without options, one SVG pixel is one output pixel. `--dpi` scales from 96 DPI. `--width` or
`--height` sets one side and keeps the proportions. With both, the artwork is placed as
`preserveAspectRatio` says. A canvas that ends inside a pixel is rounded up. An output has at most
16,384 pixels per side and 16,777,216 in all.

## What is refused

- DOCTYPE and ENTITY declarations. Some older Illustrator exports have a DOCTYPE line: delete it.
- `script`, `foreignObject` and event handler attributes, anywhere in the file.
- Every reference that is not a `#name` in the same file: links, images, `data:` content, CSS
  `url()`, `@import`, `xml:base` and stylesheets.
- Files over 16 MiB, 100,000 elements, 64 levels or 200,000 path segments, and drawings that exceed
  a fixed work budget.
- CSS beyond `*`, element, `.class` and `#id` selectors, and CSS that moves or resizes artwork.

Animations are never run. The artwork is drawn in its base state.

## What is drawn

`path`, `rect`, `circle`, `ellipse`, `line`, `polyline` and `polygon`, with all path commands and SVG
transforms, solid fills and strokes, both fill rules, caps, joins, miter limits and nested opacity.
Colors are hexadecimal, `rgb()`, `hsl()` or names.

Gradients, patterns, masks, clip paths, filters, blend modes, dashes, markers, text, images, `use`,
`switch`, nested `svg`, `paint-order`, `vector-effect`, conditional attributes and a transform on the
root are not drawn. `inspect` lists each one under `unsupported`, and `render` stops when a requested
layer uses one. `--allow-unsupported` draws the rest without it and lists it under `omitted`, so the
result differs from the artwork. Convert text and effects to plain paths in the editor to keep them.

Edges are antialiased, with 16 scanlines per pixel and exact coverage along each one. Fully
transparent pixels are always zero. No visual review is implied.

## From Python

```python
from vector_svg import load_svg, rasterize

document = load_svg('hero.svg')            # or parse_svg(data) for bytes
head = rasterize(document, 'head', width=1024)
```

`document.layers` holds the parsed groups and shapes: transforms, paints, and paths as absolute lines
and cubic Beziers. `flatten()` turns one path into points for a given scale.
