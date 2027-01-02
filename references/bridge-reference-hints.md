# Advisory hints from a 2D reference

`bridge_2d_identity_extract.py` measures a single-frame, 8-bit RGBA PNG. Its
existing output remains compatible: canvas size, visible pixel bounds, visible
aspect ratio, bottom margin, histogram and ordered suggested colors. Visible
pixels have alpha greater than zero. Bounds use Pillow's half-open pixel-edge
convention, `[left, top, right, bottom]`. Extraction does not alter the
reference or record a review.

The optional `bridge_reference_hints.py` adapter consumes an extractor result
to build bounded LookDev material suggestions and a framing recommendation.
It does not change the extractor result shape or discover resources on the
caller's behalf.

## Material suggestions

`build_hints(extracted, *, provenance, resource_id_prefix='reference',
version='1.0.0', max_swatches=16, canvas_size, bottom_margin_pixels)` builds
material suggestions and a framing recommendation from the extraction result.
Supply the provenance object from the caller; the adapter requires provenance
instead of making up an author, tool, source, time or license. The generated
`material3d` resources are validated individually with
`lookdev_contracts.validate_resource`. The ID prefix and version identify the
suggested resources. The swatch count is bounded, and malformed or excessive
counts and invalid inputs are rejected.

Suggestions follow the extractor's ordered colors, preserving named identity
palette entries ahead of histogram colors. Each extractor-provided
`linear_srgb` value is carried through exactly once. It is already converted
from sRGB hex; consumers must not convert it again. These resource documents
are starting points for an artist or downstream tool. A suggested material or
color does not approve identity, establish that source artwork is approved, or
replace human review.

## Framing recommendation

`recommend_framing(extracted, canvas_size, bottom_margin_pixels)` derives a
recommendation from visible bounds, canvas dimensions and bottom margin. It
reports how to carry the reference's subject occupancy and baseline placement
into a caller's existing bridge request. `apply_framing(request,
recommendation)` applies the recommendation to a copy of that request while
preserving its other fields. The caller remains responsible for supplying and
validating the request against the applicable bridge contract.

The recommendation does not invent a camera angle, lens, projection, world
position or physical size. Values are image-space measurements and hints; they
do not establish a 3D camera solution or guarantee visual identity. Invalid
sizes, margins, bounds, non-finite values and malformed requests are rejected.

## Command line and use

The hints CLI reads an extractor result JSON document and a caller provenance
JSON document; canvas size and bottom margin are supplied as arguments. This
keeps provenance explicit and lets extraction-only callers continue using the
existing extractor CLI and output unchanged. Hint generation is opt-in.

Review the suggested resources and framing in their normal workflows. The
adapter does not render, change a profile, approve identity or persist an
approval.
