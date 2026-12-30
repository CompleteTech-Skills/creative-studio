# Numerical ideal pendulum

`scripts/physics_pendulum.py` provides a bounded numerical example for one
mechanical assembly: a static pivot and a dynamic bob joined by an ideal,
massless arm. It is a scalar rotational solver for this geometry, not a general
rigid-body or constraint backend. It does not replace the existing physics
world, joint, or timing contracts.

## Supported assembly

The assembly contains exactly one static body and one dynamic bob, connected by
one `PhysicsJoint` of type `hinge`. The joint's `body_a` and `body_b` identify
those bodies; `anchor_a` and `anchor_b` are body-local rigid transforms.
`axis` is expressed in `body_a` (the pivot)'s local coordinates and is
transformed by the pivot's world rotation to obtain the world hinge axis. The
local anchors must coincide in world space at the initial pose. The axis must
be finite, nonzero, and perpendicular to the pivot-to-bob arm direction;
malformed or non-perpendicular axis geometry is rejected. The arm length is
the initial pivot-to-bob center distance. It must be positive, and the bob's center of mass is treated
as the point mass at the end of the arm.

The pivot may be translated and the hinge plane may be rotated arbitrarily in
world space. Initial bob position and orientation must agree with the authored
anchors and axis. The solver rejects malformed or degenerate geometry instead
of silently correcting it. Only world gravity's component in the hinge plane
causes pendulum motion; gravity parallel to the hinge axis does not.

The solver rejects nonzero joint motors (`motor_velocity` or
`motor_max_force`), break thresholds (`break_force`), connected-body collision
requests, and limits or joint properties that are not part of this ideal
hinge model. Collisions are excluded from this example. Damping, arm mass,
arm flexibility, pivot compliance, and contact response are not simulated.

## Numerical method and output

Angular position and velocity are integrated with bounded, fixed-duration
steps using the pendulum equation under constant world gravity. The solver
retains each completed solver state, then uses `physics_timing` to map requested
output times onto solved states. Output sampling therefore does not change the
integration schedule: when two output rates request a common time that is also
a solved state, that sample is identical. No shortened step is taken to meet an
output timestamp. Exact rational sample times and solver settings are retained
with the output, along with both body IDs and physical parameters.

The bob's world transform is reconstructed as a rotation about the world hinge
line through the static pivot. Its center remains at the authored arm length,
and the transformed local anchors continue to coincide. The pivot remains
static. The arm itself has no body, mass, collision shape, or rendered geometry
in the numerical model.

## Numerical checks and limits

The small-angle period is compared with `2π√(L/g_plane)`, where `L` is arm
length and `g_plane` is the magnitude of gravity projected into the hinge
plane. Energy drift and period error are measured, and reducing the fixed step
must improve the numerical result over the tested range. These checks establish
behavior only for the stated idealized model and tested settings; they do not
establish a universal error bound or exact reproduction across platforms.

The example does not implement arbitrary multi-joint assemblies, joint-limit
response, motors, breakage, collision solving, or diagnostics for unrelated
trajectories. Numerical acceptance does not provide visual or artistic review.
