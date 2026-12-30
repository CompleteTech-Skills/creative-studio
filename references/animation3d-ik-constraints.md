# Animation3D IK constraint evaluation

Animation3D constraint documents can describe `two_bone_ik` and
`multi_bone_ik` records. The schema admits their shape; executing them requires
the native Animation3D IK constraint adapter and a rig with matching
controllers. This adapter is for evaluating one native rig pose. It does not
add a scene scheduler, authoring interface, or alternate IK solver.

## Supported mapping

An IK record uses `source` to identify the final chain bone, and `chain_bones`
to name the ordered controller chain from root to endpoint. The endpoint is
that final bone's evaluated FK origin. The chain must resolve to one rig
controller, match its bone order,
and contain exactly three bones for `two_bone_ik`. `multi_bone_ik` accepts a
controller chain supported by `rig_ik.solve_ik`. Missing bones, a different
order, or a chain that does not match a rig controller is an error.

The goal is either `target_position`, a literal position in the rig's native
world coordinates, or `target`, an explicit same-rig bone target whose
evaluated FK origin supplies the goal. If `pole_target` is present, it supplies the
pole in native world coordinates; otherwise the rig controller's pole is
used. A target with another kind or a coordinate space that cannot be resolved
by this pose evaluator is rejected. It does not guess a conversion from
`local`, `parent`, actor, object, or scene space.
Records containing `target_object_id`, `position_limits`, or `rotation_limits`
are rejected with `ANIMATION_IK_SPACE`; object target conversion and
record-level limit application are not implemented by this evaluator.

`enabled: false` and frames outside the half-open `start_frame` through
`end_frame` interval leave the pose unchanged and report an inactive
constraint. The active condition is `start_frame <= frame < end_frame`; an
omitted interval boundary is unbounded. `weight` is
supported from zero through one: zero leaves the pose unchanged and one uses
the IK result. Intermediate weights blend the solved chain rotations into the
input pose. Other blend semantics are not implemented and are rejected.

Evaluation returns a detached pose. The report includes the solver's
convergence and limit diagnostics and recomputes the end-effector residual
from forward kinematics of the returned pose. An unreachable goal can produce
a valid best-effort pose with a nonzero residual and `converged: false`; this
is not treated as an exact reach.

## Limits

Only native rig pose evaluation is covered. This does not evaluate an entire
Animation3D scene, resolve external actor/object/scene targets, or change
solver behavior. Solver reachability and limits remain those of
`rig_ik.solve_ik`. This adapter does not implement `foot_plant`, `grasp`, or
other constraint types. Visual quality and production suitability require
separate review.
