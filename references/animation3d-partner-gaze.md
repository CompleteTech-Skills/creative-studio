# Partner gaze

`animation3d_partner_gaze` coordinates gaze between two loaded native rigs at
one exact scene time. `coordinate_gaze` takes each rig and a native clip name or
clip dictionary, both actor transforms, and an explicit target reference on
the partner:

```python
from animation3d_partner_gaze import coordinate_gaze

result = coordinate_gaze(
    observer_rig, observer_clip, partner_rig, partner_clip,
    observer_actor_transform, partner_actor_transform,
    {'kind': 'socket', 'id': 'face-target'},
    time=scene_time, interval=(start_time, end_time),
)
```

`time` and both interval endpoints are exact rational scene times. The active
interval is half-open: `start <= time < end`, so the end boundary and all times
outside the interval are inactive and return the sampled poses unchanged. The
coordinator samples both native clips itself at the supplied scene time.
Scene-time to native-time conversion happens once at the `evaluate_animation`
boundary. Evaluation is stateless, so callers may request times in any order.

Targets use `{kind: 'bone', 'id': bone_id}` or
`{kind: 'socket', 'id': socket_id}` and resolve only on the partner rig. A
socket position composes its authored transform with its evaluated owner bone.
No anatomy, root, or head target is inferred. Actor transforms map each rig's
canonical coordinates into scene coordinates. The target point is transformed
into scene space and then through the inverse observer transform into the
observer's rig frame. Canonical coordinates are right-handed, Y-up meters,
with column-vector composition. Invalid or singular actor transforms produce
an explicit failure.

For mutual gaze, `coordinate_mutual_gaze` takes each rig, native clip name or
clip dictionary, actor transform, and its explicit partner target reference:

```python
result = coordinate_mutual_gaze(
    actor_a_rig, actor_a_clip, actor_b_rig, actor_b_clip,
    actor_a_transform, actor_b_transform,
    actor_a_target, actor_b_target,
    time=scene_time, interval=(start_time, end_time),
)
```

It samples both native clips at the same scene time and captures both target
points from those shared pre-adjustment samples, so participant order cannot
move the other actor's target.

The coordinator delegates eye solving to `rig_facial.gaze_at` and returns
adjusted poses plus a measurement report. The report distinguishes absent
verified eye joints, invalid transforms or references, and targets outside the
rig's attainable limits. It measures the final viewing direction against the
requested point; a low angular residual is a geometric result, not a visual
review. The operation preserves all unrelated pose channels and works on
copies of the supplied poses.

This helper coordinates existing native clips and a validated interaction
interval. It does not author timelines, generate dialogue, transfer props,
render a scene, or certify artistic intent. External scene-engine behavior and
production approval remain outside this local API.
