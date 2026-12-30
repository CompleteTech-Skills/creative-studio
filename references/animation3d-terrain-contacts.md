# Animation3D terrain foot contacts

`animation3d_terrain_contacts.evaluate_foot_contacts` audits evaluated sole
positions against a `scene3d_terrain.Heightfield`. It validates the input
Animation3D clip, then compares each declared foot contact with the actual
heightfield triangles. This is a measurement utility: it does not generate a
gait, lock a foot, solve IK, or alter the clip.

## Inputs and frame boundaries

Pass the validated clip, a `Heightfield`, mapped sole samples, and frame times:

```python
from animation3d_terrain_contacts import evaluate_foot_contacts

report = evaluate_foot_contacts(clip, terrain, sole_samples, frame_times)
```

`sole_samples` maps each clip contact ID to evaluated records containing a
frame, a world-space `[x, y, z]` sole position in meters, and the explicit
space value `world`. The evaluator does not infer which rig node or bone is a
sole: the caller maps each contact to the evaluated position after forward
kinematics. `frame_times` maps each sampled frame to its finite time in
seconds. Keeping frame and time explicit makes the evaluated pose source and
the clock mapping inspectable. Frame times must increase with frame numbers.

Contact `start_frame` and `end_frame` are both included. Every integer frame
in that closed interval needs one evaluated sample and one frame-time entry.
Samples outside the interval, duplicate frames, missing frames, and spaces
other than `world` in either the clip contact or mapped samples are reported
as incomplete or unsupported input; they are not silently accepted as a
passing contact. Use the clip frame numbers as
keys, including the end frame when it is the terminal clip boundary.

The sole position must already include the rig's sole offset. For example,
map a point at the bottom of the shoe rather than the ankle or bone origin.
The evaluator measures the point provided; it does not know the shoe shape or
apply an offset on the caller's behalf.

## Measurements

At each sample, the evaluator calls `Heightfield.sample(x, z)`. That query
uses the terrain's emitted triangle split, including the cell diagonal, and
returns the triangle's upward normal. Signed surface separation is the
vertical difference from triangle height projected onto that normal: positive
values hover above the terrain and negative values penetrate it. Drift is the
world-space distance in meters from the first sampled sole position in that
contact interval. Contact tolerance comes from the clip's
`position_tolerance_m` and is measured in meters. Reports identify worst
frames for drift and surface separation so an animator can inspect the
specific evaluated poses.

The field boundary is sampleable when the point lies exactly on its edge;
positions beyond the field cannot be measured and are reported. Results
describe only the supplied samples and scalar heightfield surface. They do
not prove collision behavior between frames, account for foot orientation or
shoe volume, or establish visual approval. Inspect the animation in context
when those properties matter.
