# Parallel robotic gripper jaws

The robotic rig supports a symmetric jaw opening control for one explicit
parallel-jaw arrangement. The supported layout has exactly one bone with role
`jaw.left` and one with role `jaw.right`. Both are direct children of the same
gripper bone, and both have represented, deforming geometry. The jaw pair's
rest-pose head positions define the separation direction. The control moves
the two jaws equal distances in opposite directions along that axis in their
common gripper parent frame.

Use `jaw_controls(rig, pose, separation=amount)` from `rig_facial`. The
separation is an additional joint-center distance in meters, bounded from
`0` to `0.12`. Each jaw moves half that amount away from the other. For
example, `jaw_controls(rig, pose, separation=0.04)` adds four centimeters to
the pair's joint-center separation.

This control composes with an existing pose. It preserves the shoulder and
other ancestor transforms, the gripper's slide translation, and unrelated pose
channels. It changes the relative separation of the paired jaws; it does not
replace the gripper slide or introduce a grasp solver. Reapplying a requested
opening starts from the same authored rest separation, so repeated calls do
not accumulate displacement.

The `separation` value describes joint-to-joint separation adjustment. It is
not a measurement of the free space between the jaw surfaces. Shell thickness,
deformation, mesh shape, skinning, and the current ancestor pose affect actual
surface clearance. Measure deformed shell vertices in the resulting pose when
clearance matters; do not infer collision-free grasping from the joint value.

Layouts with missing or duplicate jaw roles, jaws under different parents,
unrepresented jaws, or a zero rest separation axis are unsupported. Invalid
and non-finite requests are rejected. This narrow layout check avoids guessing
which bones or geometry constitute a gripper.

The robotic demo's `jaw.left` and `jaw.right` pair is the reference layout.
No template data, generated example, physics behavior, collision detection, or
grasp inverse kinematics is changed by this control. Automated tests exercise
the real demo geometry and pose math; they do not establish visual or
production approval.
