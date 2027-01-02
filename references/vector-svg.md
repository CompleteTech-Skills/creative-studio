# Layered SVG artwork

`scripts/vector_svg.py` reads a layered SVG from Inkscape, Illustrator or Figma and draws its
layers as transparent PNGs. It needs Python and Pillow, and nothing else.

```sh
python scripts/vector_svg.py inspect --file hero.svg
python scripts/vector_svg.py render --file hero.svg --output hero.png --width 1024
python scripts/vector_svg.py render --file hero.svg --output head.png --layer head --dpi 192
```

Both commands print JSON. Artwork, size and file errors print JSON to stderr and exit with status 2.
Errors include the line when it is available and omit input values and local paths. `render` creates
a new file. Input and output paths must be valid UTF-8.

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
| `transform_origin` | An explicit `transform-origin` in `viewBox` units, or null. Percentage positions use the box dimensions measured from the coordinate system origin. |
| `shapes` | How many shapes the layer draws. |

Every render covers the whole document canvas, so separately drawn layers stack without offsets.
Repeat `--layer` to combine layers in document order. The top-level `opacity` field from `inspect`
gives the root opacity. It fades the result after the requested layers are combined. When root
opacity is below 1, stacking separately rendered PNGs can give different opacity where layers overlap.
When a selection includes clipped artwork, the renderer combines the layers on shared scanlines
before rounding each pixel. Stacking separate PNGs can then change edge pixels even at full opacity.

## Size

Without options, one SVG pixel is one output pixel. `--dpi` scales from 96 DPI. `--width` or
`--height` sets one side and keeps the proportions. With both, the artwork is placed as
`preserveAspectRatio` says. A canvas that ends inside a pixel is rounded up. An output has at most
16,384 pixels per side and 16,777,216 in all.

Inline CSS `width` and `height` on the root take precedence over its XML dimensions. Use absolute
lengths, `auto` or `100%`. With `auto` or `100%`, the size follows the viewBox.

## What is refused

- DOCTYPE and ENTITY declarations. Some older Illustrator exports have a DOCTYPE line: delete it.
- `script`, `foreignObject` and event handler attributes, anywhere in the file.
- Every reference that is not a `#name` in the same file: links, images, `data:` content, CSS
  `url()`, `@import`, `xml:base` and stylesheets. The reader rejects `image()`, `src()`,
  `image-set()` and `-webkit-image-set()` because they can load images from strings.
  Links cannot have a nonempty `ping` list.
- Files over 16 MiB, 100,000 elements, 64 levels or 200,000 path segments, and drawings that exceed
  a fixed work budget. Each applied style property value is limited to 2,048 characters, including
  values from SVG presentation attributes. Stylesheets can have up to 50,000 selectors and
  share a budget of 200,000 declaration entries with inline styles. Across all fills and strokes,
  drawing can sample up to 4 million curve points, visit 4 million pixel rows including gaps and
  process 60 million edge crossings. Clipped rendering can hold up to 524,288 scanline
  intervals at once and process up to 60 million span operations per render across blends,
  opacity changes, clip unions and intersections, and pixel coverage. Reports have a 64 MiB
  budget that counts escaped names each time they appear and reserves space for the other
  fields in each record.
- CSS beyond `*`, element, `.class` and `#id` selectors. Geometry uses SVG attributes, with inline
  root width and height also supported. Logical sizes and minimum and maximum dimensions
  are refused. Use a single supported keyword such as `inline`, `block` or
  `none` for `display`. The reader rejects `display: contents`. Use `visible`, `hidden` or `collapse` for `visibility`.
  The `all` shorthand and CSS transforms (including `-webkit-transform`) are refused.
  Use an SVG `transform` attribute. Both `transform-origin` and `-webkit-transform-origin` work.
  Only `view-box` is supported for `transform-box` on shapes and groups.
  Expressions such as `var(--state)` are refused.
- Media queries on CSS stylesheets. Plain `all`, `screen` and `print` media types can be listed together.
  A sheet applies if the list includes `all` or `screen`, or if no media type is specified.

Animations are never run. The artwork is drawn in its base state. This reader handles the SVG
elements and styles described here. It ignores unknown elements and unrelated CSS properties.
It does not certify the source file for use in a browser.

## What is drawn

`path`, `rect`, `circle`, `ellipse`, `line`, `polyline` and `polygon`, with all path commands and SVG
transforms, solid fills and strokes, both fill rules, caps, joins, miter limits and nested opacity.
Colors are hexadecimal, `rgb()`, `hsl()` or names.
Strokes wider than a small closed shape can fill its center. Editors that leave a hole in the
stroke may show a different result.

Local `clip-path="url(#id)"` references on shapes and groups draw clip paths in user space.
Clip silhouettes are combined, and nested clips intersect at the same sampling resolution as fills.
Transforms and `clip-rule` apply. Empty clips hide their contents. Missing, cyclic and non-clip
references, object-bounding-box units, text, `use` and CSS shapes in clips are reported as
unsupported. If a clip uses `fill-box`, `stroke-box`, `content-box` or `border-box` for
`transform-box`, each layer that references it reports `clip-path`. Malformed transforms
still stop inspection. Root clips are also unsupported.

Straight SVG extrusion does not support clips: it rejects shapes with their own
clip. Callers traversing groups must also reject shapes under any clipped
ancestor; an isolated shape does not retain its parent groups.

Gradients, patterns, masks, filters, blend modes, dashes, markers, text, images, `use`,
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
and cubic Beziers. Shapes and groups expose an optional `clip` record. `flatten()` turns one
path into points for a given scale.

## Propose a character decomposition

The Python adapter creates a new pending decomposition from visible top-level layers:

```python
from vector_svg_decomp import convert_svg

manifest = convert_svg('hero.svg', 'output/hero-decomposition')
```

Optional `width`, `height` and `dpi` follow the renderer's size rules. Each visible layer
proposes a binary ownership mask on the full canvas, in paint order. The decomposition
uses frontmost ownership and the flattened render's pixels, including partial alpha. It
rejects unsupported visible features, empty layers and proposals with no visible owned
pixels. Layer names and pivots are suggestions, not semantic or artistic approval. An
explicit layer transform origin maps to source pixels when it lies on the canvas;
otherwise the center of the layer's rendered bounds is used. The SVG SHA-256 is stored
in `extensions.vector_svg.sha256`; the package archives the flattened PNG as its source,
not the SVG file. Keep the original SVG separately. Review the pending components and
pivots through the normal decomposition workflow.

When the composite uses shared scanlines, every ownership render uses the same compositing
mode. Root opacity applies to the flattened image only.
