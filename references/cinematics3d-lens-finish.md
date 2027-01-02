# Cinematic lens finishes

This reference describes the in-memory pixel operations for the registered
halation and vignette effects. These operations are deterministic numeric
filters; they do not execute a renderer, convert color spaces, or establish
visual approval. They preserve the input array and return a separate result.

## Processing order

Halation is a `linear-composite` effect. Apply it to scene-linear HDR RGB
before the display transform, after the source render and any earlier
scene-linear compositing. Its highlight extraction and spatial spread must see
linear light, including values above 1. The vignette is a `display` effect.
Apply it after display conversion and before delivery encoding. Grain is also a
display-stage effect; explicit effect order determines the order between
same-stage effects. Do not apply vignette to scene-linear HDR and do not place
halation after display conversion.

The intended sequence is:

`scene render → scene-linear compositing and halation → display conversion → vignette and other display effects → delivery encoding`

The registry assigns halation to `linear-composite` and vignette to `display`.
This stage distinction is part of the existing effect-stack ordering contract.

## Halation

`cinematics3d_halation.apply_effect(frame, effect, *, alpha=...)` accepts a
nonempty H × W × 4 NumPy float32 or float64 array. RGB is finite scene-linear
color and may include negative or HDR values. Alpha coverage is finite and in
[0, 1]. `alpha` must declare `straight` or `premultiplied`; in the latter case
RGB already contains coverage. The operation validates the complete existing
effect record before using its registered `strength` parameter, in [0, 1]. It
returns an H × W × 4 float64 copy.

The filter extracts positive highlight energy above scene-linear value 1.0,
tints it warm with `(1.0, 0.35, 0.08)`, and spreads it with a bounded 9 × 9
separable box filter (radius 4 pixels). Each axis has uniform weights; samples
outside the image are zero and edge windows are not renormalized. This finite
local footprint is predictable on rectangular images and avoids a full-frame
convolution. The filter weights light by source coverage, accumulates in
covered color, and limits spread to covered destination pixels. Hidden RGB
under zero alpha does not contribute a fringe, and input coverage is preserved.
Strength scales the spread added to the original image. The operation does not
clamp scene-linear RGB to display range. Disabled effects and zero strength
return a numerically unchanged independent copy after validation.

## Vignette

`cinematics3d_vignette.apply_vignette(pixels, effect, *, alpha=...)` accepts a
nonempty H × W × 4 NumPy float32 or float64 array of finite normalized display
samples in [0, 1]. `alpha` declares either straight or premultiplied coverage;
alpha itself must be in [0, 1]. The registered `strength` is in [0, 1] and
`radius` is in normalized-image units in [0.01, 2].

The vignette computes distance from the geometric image center using pixel
centers at integer array coordinates `(x, y)`, with center
`((width - 1) / 2, (height - 1) / 2)`. Distance is normalized by the center to
corner distance, so radius is meaningful for rectangular as well as square
images. Beyond the configured radius, normalized distance maps to a smoothstep
fade ending at the corner; strength controls the maximum darkening. RGB is
multiplied by the same spatial factor in either alpha representation, while
coverage is unchanged. Active processing clears hidden RGB at zero-alpha
pixels; it does not use those values to affect other pixels. Disabled effects
and zero strength return an unchanged independent copy after validation.

These APIs only transform already-decoded arrays. The caller remains
responsible for supplying truthful color-space and alpha metadata, arranging
the effect stack at the correct stage, and verifying any rendered or encoded
output separately.
