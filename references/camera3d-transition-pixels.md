# Camera3D transition pixels

`scripts/camera3d_transition_pixels.py` applies one already validated
`camera3d-transition` document to two decoded in-memory frames. It is a bounded
CPU pixel operation. It does not schedule shots, render sources, decode media,
or encode output. The caller supplies the exact overlap sample and both frames;
the module does not read paths or infer missing frames.

## API and inputs

`apply_transition(outgoing, incoming, transition, position, *, start_frame,
duration_frames, input_encoding='scene-linear-srgb',
output_encoding='scene-linear-srgb', alpha='straight',
output_alpha='straight')` returns a new RGBA
image. `transition` must validate as a Camera3D transition document. The exact
integer or rational `position` is a frame position; float positions and booleans
are rejected. The supplied start and positive duration define the non-cut
half-open interval `[start_frame, start_frame + duration_frames)`. A cut has no
positive overlap image operation and selects outgoing before its boundary and
incoming at and after it.

Both input frames must be NumPy `float32` or `float64` arrays with matching
nonempty `height × width × 4` shape, finite channels, and alpha in `[0, 1]`.
The pixel budget is 1,000,000 and is enforced before output allocation.
`input_encoding` and
`output_encoding` must both declare `scene-linear-srgb`; any other or mismatched
encoding is rejected. There is no implicit transfer curve, primary conversion,
resize, or tone map. `alpha` explicitly declares shared input association as
`straight` or `premultiplied`; `output_alpha` explicitly chooses the returned
association. The operation converts RGB to associated form for arithmetic and
converts to the requested output convention. It never infers association from
edge values or metadata.

RGB is scene-linear and may be negative or above 1, including HDR highlights.
RGB is never clamped. Alpha is coverage and remains within `[0, 1]`. Fully
transparent input pixels contribute zero RGB regardless of hidden stored RGB;
zero-alpha output is transparent black. The output is a new image and neither
input is modified.

## Timing and transition behavior

For a non-cut overlap, raw progress is `(position - start_frame) /
duration_frames`, in `[0, 1)`. The exclusive end is not sampled by this
function; the caller uses the incoming frame there, matching
`cinematics3d_transitions` half-open timing. A one-frame overlap is valid and
its only frame is at progress zero. Rational positions retain fractional
progress without rounding.

The transition document selects one of these operations:

- **Dissolve:** blend outgoing into incoming by the curved progress.
- **Fade:** fade outgoing to `color_rgba`, then from that color to incoming.
  The supplied color is scene-linear RGB with its authored alpha. The fade
  amount reaches exactly one at progress `1/2`, so the midpoint is the color
  plate; each half uses its own normalized linear or smoothstep progress.
- **Wipe:** reveal incoming from the declared `left`, `right`, `up` (top), or
  `down` (bottom) edge. A pixel switches as a whole when its center crosses
  the moving edge. There is no implicit antialiasing or resampling.

`linear` uses progress directly. `smoothstep` uses `p*p*(3 - 2*p)` and keeps
the same endpoints. Dissolve and fade use the eased progress. Wipe uses eased
progress for its edge position. Pixel centers are at `(x + 0.5) / width` from
the left and `(y + 0.5) / height` from the top. Left reveals centers from low
horizontal coordinates; right mirrors it. Up reveals from low vertical
coordinates; down mirrors it. At zero progress no center has crossed; at one
all centers have crossed.

Dissolve and fade mix associated RGB and alpha, then convert to the requested
output association. A zero-alpha straight output is transparent black. Wipe
selects the complete RGBA pixel from one frame while honoring the same input
and output association declarations. This prevents transparent-edge color
fringes while preserving HDR values.

## Bounds and failures

The implementation rejects empty or ragged images, mismatched dimensions,
nonfinite channels, invalid alpha, invalid transition documents or samples,
unsupported encodings, and images above its pixel budget. It does not silently
clamp invalid inputs or declare a color conversion. Output allocation is
proportional to the bounded image size; this is not a process-wide memory cap.

Array-level examples and hand-computed expectations are in
`tests/test_camera3d_transition_pixels.py`.
