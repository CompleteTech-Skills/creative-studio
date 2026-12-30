# Cinematics3D shutter subframe exposure

`cinematics3d_subframes.integrate` combines actual scene-linear RGBA images
that a caller has already evaluated at the shutter sample times. It uses
`cinematics3d_shutter.plan` for exact coverage and sample positions. It does not
evaluate a scene, create intermediate poses, or call a renderer. This is a
numeric exposure adapter; it does not establish native renderer motion blur.

## Input contract

Call `integrate(effect, frame, fps, shot_start, shot_end, samples, *, alpha,
output_alpha, shot_id)`. The effect is a validated enabled
`cinematics3d-effect` whose operation is `motion-blur`. `frame`, `shot_start`,
and `shot_end` are Cinematics3D stamps with exactly `frame`, `ticks`, and
`ticks_per_frame` fields; the tick rate is one million ticks per frame. `fps`
is the positive rational frame-rate mapping accepted by the shutter planner.
The v1 effect supplies `shutter_frames` and `samples`. Integration passes
those values to the planner with centered placement and zero offset. The
planner preserves fractional frame positions without rounding.

`shot_id` is the identity of the shot whose exposure is being built. `samples`
is the complete sequence of mappings, each shaped as:

```python
{
    "time": {"frame": 12, "ticks": 250000, "ticks_per_frame": 1000000},
    "shot_id": "shot-a",
    "rgba": [[(0.0, 0.0, 0.0, 1.0)]]
}
```

Each time must exactly match one planned sample, and each sample identity must
equal `shot_id`. The set must contain every expected planned time exactly once;
missing, duplicate, extra, or cross-shot samples are errors. A supplied image
is a nonempty rectangular row sequence of four-component pixels. All images
must have the same dimensions. Every component must be a finite real number;
alpha must be in `[0, 1]`. RGB is scene-linear sRGB and can contain negative or
HDR values. No transfer function or display conversion is applied. Inputs are
validated as a complete set before the output image is returned.

`alpha` declares whether the input RGB is `straight` or `premultiplied`.
`output_alpha` must explicitly declare `straight` or `premultiplied` as well.
Straight RGB at zero alpha is ignored. Premultiplied input with zero alpha
contributes zero RGB. The result is a new image and inputs are not modified.

## Integration and memory

The planner places uniformly spaced midpoint samples across the shutter
interval. Integration gives each planned sample equal weight. RGB is converted
to premultiplied form for accumulation, then converted to the requested output
alpha convention. This avoids mixing uncovered edge colors into partially
covered pixels. For `output_alpha="straight"`, a zero accumulated alpha
produces zero RGB.

The adapter bounds image size and processes pixels in bounded chunks; it does
not construct a full image-sized stack of all subframes. Caller-owned sample
images and the returned image still occupy memory proportional to image size
and sample count. The chunk bound limits additional working storage, not total
process memory.

A zero-width shutter is a deliberate single-instant exposure: all planned
positions coincide, and the image at that exact time is returned after
validation and requested alpha conversion. Provide that instant once; repeated
sample records are still duplicates and rejected. A nonzero shutter requires
every distinct planned instant.

## Example

```python
from cinematics3d_subframes import integrate

image = integrate(
    effect, frame, fps, shot_start, shot_end, evaluated_samples,
    alpha="straight", output_alpha="premultiplied", shot_id="shot-a",
)
```

The caller must obtain and label each actual RGBA subframe at the exact planned
time. The adapter only checks the supplied identity and time tags; it cannot
prove that the pixels came from the claimed scene or that a renderer evaluated
the claimed instant. It cannot synthesize missing samples, prevent a caller
from lying about provenance, or demonstrate native blur support, rendered
quality, or artistic approval.
