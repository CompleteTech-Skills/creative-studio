# Gaze review

`rig_gaze_review.review_gaze(rig, pose, target, head_follow=0.0,
vergence=True)` aims a copy of the supplied pose with `gaze_at`, applies the
rig's existing constraints, and measures the final constrained pose. It does
not change the supplied pose or write rig data.

The helper uses the eye IDs in `rig.manifest['facial']['eyes']` and the rig's
existing eye-axis convention: local positive Z is forward. It evaluates final
forward kinematics, so parent/head follow and all authored constraints are
included. For each configured eye it reports angular error in radians,
closest distance from the target to the forward gaze ray in meters, and
`target_behind` when the target lies behind the eye's evaluated forward
ray. A target behind the ray is also reported as a failed aim; the distance is
the distance to the closest point on the forward ray, whose origin is the eye
joint's evaluated world position.

If the rig has no represented eyes, the report has `anatomy_status: unavailable`
and an empty `eyes` mapping. With represented eyes, `anatomy_status` is
`available`; each eye entry carries `available: true` alongside its numeric
result. This is distinct from an available eye whose measured error is zero. The helper does not infer anatomy or change left/right labels.

The supplied pose is read-only from the caller's perspective. The review uses
only the rig, pose and target; it adds no animation channels, constraints,
morphs or persistent review records. Targets are world-space positions in
meters, matching the native rig coordinate contract.

```python
from rig_gaze_review import review_gaze

target = [0.0, 1.5, 2.0]
report = review_gaze(rig, pose, target, head_follow=0.25, vergence=True)
```

The result is numerical rig evidence, not a visual or artistic approval. It
measures the evaluated transforms and does not claim that an eye mesh visually
tracks the target.
