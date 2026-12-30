# Sampled rigid-body penetration diagnostic

`scripts/physics_penetration.py` provides a read-only diagnostic for completed
PyBullet rigid solver-state documents. It checks the world hash, body identities,
body count, exact step order and finite transforms before testing any pairs. The
supported input is the rigid adapter's centered, single box or sphere profile
with its default collision filtering. Other collider layouts and filtering
settings are rejected.

The `inspect(world, solver_states, penetration_tolerance=1e-4)` function returns
a diagnostic mapping labeled `sampled geometry only`, with status and details.
The details identify the offending body pair, measured penetration depth, first
failing solver step, last valid exact solver time (if available), and practical
remediation. The tolerance is in meters; contact at or below the threshold is
accepted. Pair and step limits bound the work.

The diagnostic uses `physics_timing.clock(world)` and the retained effective
solver step to map integer solver steps to exact rational seconds. It does not
use displayed frame numbers as solver steps. Every completed sample is checked,
so an overlap between two clean output-frame poses can still be reported. Box
and sphere geometry is measured with `physics_rigid.overlap`, including rotated
boxes and sphere-box pairs. Input documents are not modified.

This is **sampled geometry only**: it measures the admitted primitive shapes at
the supplied completed solver states. It does not execute or validate a
physical solver, infer contact forces, verify caches, or publish output. A clean
result does not establish that unsampled motion was collision-free or that the
simulation is physically correct. Cache verification and publication remain
the responsibility of their existing workflows.
