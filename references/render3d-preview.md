# Render3D display previews

`render3d.py preview` writes a bounded PNG for inspecting one saved Render3D
image. It reads the selected image with `render3d_verify.decode_image`, using
the output settings in a validated Render3D request. Choose the pass explicitly;
the tool does not guess from a filename or silently switch passes. This command
only creates a display copy. It does not modify the source image, its master,
verification status, caches, or renderer state.

## Example

For a depth pass, provide a linear EXR request that includes `depth`, and choose
a finite positive near/far interval with `near < far`:

```bash
python scripts/render3d.py preview \
  --request request.json \
  --source output/passes/depth/000000.exr \
  --pass depth \
  --destination previews/depth-000000.png \
  --near 0.1 \
  --far 25
```

The destination must not already exist. The command prints a JSON report after
the PNG is written. The report includes the source SHA-256 digest, selected
pass, mapping name and mapping parameters, dimensions, and destination image
identity. Keep the report with the preview when recording how a display image
was produced.

For a color pass, omit the depth range:

```bash
python scripts/render3d.py preview \
  --request request.json \
  --source output/frames/000000.png \
  --pass combined \
  --destination previews/frame-000000.png
```

## Display mappings

- **Combined and albedo color:** PNG samples stay in display encoded space;
  they are not decoded and encoded a second time. Linear EXR color samples use
  the standard linear-to-sRGB transfer function and are clamped to the display
  range. The mapping is a simple inspection view, not a color-managed master.
- **Normal:** signed vector components in `[-1, 1]` map to display channels by
  `(component + 1) / 2`. This makes negative and positive directions visible
  around middle gray; it is not a lighting or surface-quality evaluation.
- **Depth:** values map linearly from the user-selected near/far interval to
  black/white. Values at or nearer than near map to black; values at or beyond
  far map to white. A nonfinite, nonpositive, or reversed/equal range is
  rejected instead of producing a misleading image; a zero near plane is allowed.

Where the decoded source has alpha, the preview preserves it. Color channels
are converted for display without treating transparent pixels as opaque.
Preview PNG output is 8-bit RGBA when a color or normal pass has alpha and 8-bit
RGB otherwise. A depth pass is grayscale.

## Bounds and interpretation

The source is decoded under the request's Render3D image contract and its
`storage_bytes` and `memory_bytes` resource limits. The request's render timeout
does not apply because preview decoding does not start a render. The caller may
set lower decoder budgets; higher values are capped by the request.
Malformed images, unsupported pass/channel layouts, a pass absent from the
request, and output destinations that already exist are errors. The output is
published only to a fresh destination and is subject to a bounded PNG size;
the preview path does not replace files.

A preview is a convenient display transformation of decoded pixels. It does
not prove that a renderer executed, that a pass is artistically correct, or
that a frame is approved. Keep source verification and review evidence as
separate records. PNG inputs are already in display space; EXR color is treated
as linear, while normal and depth remain data and use their explicit mappings.
