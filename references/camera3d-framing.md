# Scene3D camera framing

`scene3d_evaluate.frame_camera(evaluation, render, targets, **options)` returns a
read-only camera proposal for one evaluated Scene3D frame. It accepts one node ID
or a group of up to 128 IDs. Each target contributes its evaluated world-space
axis-aligned bounds, so separated subjects are framed together. When native
deformation is active, evaluate with `sample_geometry=True`; the inexpensive
evaluation without sampled native geometry is rejected for affected bounds.

The solver keeps the evaluated camera orientation and optical settings fixed. It
uses `camera_matrices()` for the actual projection and raster, then translates the
camera to fit all eight corners of every target box. The result reports a proposed
world-space `transform` and `world_matrix`, plus measured pixel margins for the
projected bounds. It does not
edit the evaluation, authored scene, camera node, or shot.

## Options

| Option | Meaning |
| --- | --- |
| `margins` | Optional `{left, top, right, bottom}` pixel distances inside the raster. Defaults to zero on each side. Values must be finite, nonnegative, and leave a nonempty safe rectangle. |
| `safe_rect` | Optional `{left, top, right, bottom}` pixel-edge coordinates for the allowed rectangle, with origin at the raster's upper-left. Defaults to the whole raster. |
| `max_travel` | Optional finite, nonnegative maximum translation distance in meters from the evaluated camera position. |

When both `safe_rect` and `margins` are supplied, margins inset the rectangle.
The raster dimensions, pixel aspect, projection, near/far clipping planes and
camera travel limit all constrain the proposal. A fit fails with a typed `RigError`
when the safe rectangle is empty, a target has no usable bounds, the required
translation exceeds its travel limit, or the corners cannot lie within the
clipping interval. Orthographic framing also fails when the fixed orthographic
gate is too small for the group; the solver does not resize the gate.

The proposal keeps the fixed orientation, including for parented cameras. Its
transform is expressed in world space; applying it to a parented camera requires
converting the proposal through the parent's inverse world transform. The
evaluator and solver do not apply the proposal automatically.

Framing considers geometry bounds only. It does not test occlusion, visibility
through materials, composition quality, or rendered pixels, and it does not
provide visual review or production approval.
