# Measured Scene3D velocity at a cut

`scripts/continuity_velocity.py` measures translational continuity for an
explicit link between two Scene3D shots. Call
`measure_cut_velocity(project, link, source_root=None)`. The link supplies
`outgoing` and `incoming` records, each with `scene`, `shot`, `node`, and
`sample_times` fields, plus an affine 4×4 `mapping` or a Scene3D translation,
rotation, and scale transform from outgoing world coordinates into incoming
world coordinates, a numeric `tolerance`, and a `units` string. Sample times
are exact rational seconds relative to each shot.
The caller identifies the nodes explicitly; the tool does not discover matches
or infer whether an editorial cut is acceptable.

Each sample is converted through the selected shot's exact frame rate and
evaluated by `scene3d_evaluate.evaluate_scene` at its exact frame. A frame must
be inside its shot's half-open interval `[0, duration_frames)`. At least two
distinct, increasing samples on each side are needed. The outgoing estimate
uses the final two outgoing samples; the incoming estimate uses the first two
incoming samples. The report names those exact samples, including the actual
last outgoing sample time and frame. A terminal frame equal to
`duration_frames` is never silently evaluated or substituted.

For evaluated world positions `p0` and `p1` at times `t0` and `t1`, the measured
velocity is `(p1 - p0) / (t1 - t0)`. These are one-sided finite differences in
world units per second. They are not exact instantaneous velocities, and the
report does not claim acceleration or motion between the supplied samples.
Scene3D's evaluated world position includes its hierarchy, so movement inherited
from a parent contributes to the measured result.

The outgoing velocity is converted into incoming world coordinates using only
the linear 3×3 part of the explicit mapping. Translation moves positions but
does not change velocity. The incoming and mapped outgoing vectors are compared
by their residual vector and magnitude, in the supplied world units per second.
The supplied tolerance determines the reported within-tolerance result; it
does not decide an editorial exception.

The record includes availability and reason, the explicit link and node
identities, each scene and shot evaluation identity, requested and evaluated
sample times and frames, positions, the sample pairs used for each finite
difference, both measured velocity vectors, the mapped outgoing vector,
residual vector and magnitude, units, tolerance, and the `finite-difference`
measurement kind. Evaluation identities preserve the exact scene and shot
path, ID, and version returned by the evaluator.

## Examples

At 24 fps, a node moving 2 world units per frame has a velocity of 48 units per
second. At 48 fps, a node moving 1 unit per frame has the same velocity. With
exact sample times, the estimates compare equal even though the frame rates and
frame deltas differ. Comparing frame deltas directly would incorrectly report
different motion.

If the outgoing scene is rotated 90 degrees relative to the incoming scene,
the caller supplies that rotation in the mapping. An outgoing velocity along
its positive X axis then compares with the incoming velocity along the
corresponding rotated axis. Mapping translation does not enter the velocity
calculation.

If a child is stationary under a parent translating at a constant rate, its
evaluated world positions move with the parent. The finite difference therefore
measures the parent's contribution without a separate parent-motion estimate.

If the incoming samples run in the opposite direction, their velocity points
opposite the mapped outgoing vector. The residual records the reversal, even
when the two speed magnitudes match.

## Unavailable measurements

The report marks a measurement unavailable when either side has a gap or jump
that prevents a valid comparison, has fewer than two usable distinct sample
times, or uses a mapping the implementation cannot support. It also preserves
the reason instead of substituting a zero vector. A caller must resolve or
explicitly accept such conditions through its own editorial process. The
measurement does not choose a replacement node, repair a mapping, or approve a
cut.
