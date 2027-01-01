# Kinematic prop pickup

`physics_grip.pickup_prop` is a bounded operation for attaching an unowned prop to
one named hand socket on an articulated rig. It uses the rig attachment and IK
contracts; it does not add a second socket or transform convention. The caller
names a prop-local grip and the requested hand socket, and supplies the rig,
current pose, prop and expected owner state.

The prop's `grips` field maps grip IDs to local transform dictionaries using
the same translation, rotation and scale fields as its `transform`. Call
`pickup_prop` with explicit `chain_id`, `socket_id`, `grip_id`,
`expected_owner`, `position_tolerance_m` and `orientation_tolerance_rad`.

## Admission and result

Pickup resolves the grip in prop-local coordinates and the socket on the
requested rig. The socket must belong to the selected IK chain's endpoint. The
prop's current owner must equal the explicitly expected owner (normally
`None`). Position and angular tolerances are required, finite, and
nonnegative. A missing name, wrong endpoint, stale owner, invalid tolerance,
unreachable target, non-converged solve, or error beyond either tolerance
rejects the operation.

The solve is checked against the evaluated resulting pose. Position error is
the world-space distance between the transformed prop grip and hand socket;
angular error is their world-space orientation difference in radians. Both
must be within their caller-supplied tolerances. Solver convergence alone is
not sufficient. On success, the returned held prop is attached with its
world transform preserved at pickup, so the prop does not jump when its local
grip is offset or rotated. The returned pose and prop are new values. A held
prop cannot be picked up again as if it were unowned.

On every failure, the operation raises an error and leaves the supplied pose
and prop unchanged. It does not partially apply an IK pose or alter ownership.
Callers should retain the returned pose and prop together as one pickup result.

## Authority while held

While held, the named hand socket is authoritative for the prop's world
transform: each evaluated prop transform is the socket world transform
composed with the prop's stored socket-relative transform. Animation or the
caller-provided evaluated rig pose therefore moves the hand and carries the
prop kinematically. This pickup operation does not make the prop a dynamic
body or resolve contacts.

Release velocity, cross-character transfer, collision response and physics
solver integration are outside this contract. They require separate explicit
operations and runtime evidence; successful kinematic pickup does not establish
physical carrying or release behavior.
