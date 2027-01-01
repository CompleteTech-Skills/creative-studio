# Cinematics3D vector blur preview

`scripts/cinematics3d_vector_blur.py` provides a bounded, renderer-free preview
from already decoded RGBA and motion-vector passes. It is an explicitly
approximate image-space operation. It does not evaluate a scene or render
subframes, and it does not change the native renderer capability claims.

## Call

```python
from cinematics3d_vector_blur import preview_motion_blur

result = preview_motion_blur(
    layout, buffers,
    frame=frame, shot_start=shot_start, shot_end=shot_end, fps=fps,
    sample_count=16, shutter_width=0.5,
    allow_approximation=True,
)
```

`layout` and `buffers` use the planar pass format accepted by
`cinematics3d_passes.validate_passes`. The requested layout must contain one
`rgba` pass with channels ordered `R`, `G`, `B`, `A`, and one two-channel
`vector` pass with channels ordered `X`, `Y`. Their dimensions, frame, camera,
and view layer must agree. Pass validation checks finite floating-point
samples and RGBA alpha in [0, 1]. Input RGBA is premultiplied scene-linear
color; the caller must provide that representation truthfully.

`frame`, `shot_start`, and `shot_end` are Cinematics3D frame stamps, and `fps`
is a positive rational frame-rate mapping. `sample_count` and
`shutter_width` correspond to the registered motion-blur effect's `samples`
and `shutter_frames` parameters. The function delegates temporal placement and
shot coverage to `cinematics3d_shutter.plan`. `allow_approximation` must be
exactly `True`; otherwise the function rejects the request. `visibility`, when
provided, names a requested matte pass for the shared pass validator. `max_work`
bounds pixel-sample work (default 16,777,216), and images are limited to
1,048,576 pixels. Invalid or exceeded bounds fail before processing.

The returned image is separate from the input buffers. Motion vectors are in
pixels per frame, with +X to the right and +Y up. Image rows are stored from
top to bottom, so vertical sampling converts the vector's Y component to the
opposite row direction. The preview samples along the shutter interval using
the registered sample count, clamps taps at image edges, and averages color
and coverage in premultiplied form. Fully transparent pixels remain
transparent; RGB is not unpremultiplied during the accumulation.

Invalid buffers, pass identity mismatches, missing required passes, shutter
coverage outside the half-open shot interval, and excessive work raise a clear
error. In particular, a shutter that reaches across a cut is rejected even if
some sample points would remain within the shot.

## Approximation limits

This preview transports the current pixel's color along its motion vector. It
cannot discover surfaces revealed behind moving objects, resolve foreground
and background occlusion order, or reconstruct correct visibility at shutter
subframes. It also cannot replace vectors with camera or object motion that the
supplied pass does not encode. Disocclusion, layered motion, transparency, and
motion-vector discontinuities can therefore produce smearing or missing detail.

This is not true subframe accumulation: no temporal scene states are evaluated
and no native motion-blur renderer is invoked. A successful preview is not
evidence that a backend supports motion blur, nor proof of a rendered effect,
visual review, or production approval. Native render capability and actual
rendered-pixel evidence remain separate requirements.
