# Rig contact frame trace

`trace_contact_metrics(rig, clip, fps, *, max_frames=10000)` in
`rig_contact_trace.py` is an opt-in diagnostic for locating planted hand or
foot motion that a compact contact summary can miss. It returns the clip ID,
version, canonical content SHA-256, requested FPS, evaluation count, unsampled
intervals, and per-contact measurements. The existing `contact_metrics`
summary keeps its seven scheduled observations per contact and its report
format. The trace does not change clip validation thresholds, contact
activation, or IK solver behavior.

## Evaluation

The trace evaluates frame times at the requested rate within the clip and adds
contact start and end boundaries. Coincident frame and boundary times are
evaluated once for the whole clip, then shared by every contact active at that
time. `max_frames` bounds unique evaluations, including boundaries. If the
schedule exceeds this bound, the function reports a work-limit error rather
than silently truncating the diagnostic.

At each time, evaluation follows the native animation path: authored channels,
constraints, then active contact solves. The final pose is measured after all
of those operations. Each active chain's terminal bone world position comes
from FK on that final pose. This matters when chains overlap: a later solve can
move the endpoint of an earlier contact, so solver-local residuals alone do
not represent the final observed error.

Contacts use the native half-open interval `[start, end)`. The clip terminal
is also active when a contact ends exactly at the clip duration, matching
`contact_is_active`. Both contact boundaries are included in the trace
schedule, even when an end boundary is inactive under the half-open rule; this
makes the transition observable. Only active observations contribute that
contact's residual, drift, orientation error, and convergence. The first
active observed endpoint is the reference for planted drift.

## Results and interpretation

Each contact row reports `id`, active `samples`, `worst_frame`, `worst_time`,
`max_error_m`, `max_drift_m`, and `converged`. `max_error_m` is the
largest final FK distance from the target; `max_drift_m` is the largest
movement from the first active planted endpoint. The worst frame and time
identify the observation with the largest target residual. Solver convergence
is reported separately from these geometric measurements: an unreachable goal
can have a finite target residual and a non-converged solve.
`max_orientation_error_rad` is null if neither the contact nor its IK chain
supplies an orientation goal. Top-level `samples` is the sum of active contact
observations; `evaluation_count` counts unique clip-time evaluations and is
zero when the clip has no contacts.

`unsampled_intervals` identifies gaps between observations that contain no
sample strictly inside the interval. The maximum observed error is not a
continuous-time maximum and cannot prove that no brief slip occurred in those
gaps. A higher requested rate can narrow them within the work bound. Explicit
contact boundaries remain scheduled regardless of frame-grid alignment.

The trace measures the native rig evaluator's sampled result. It does not
change the existing seven-sample `contact_metrics` summary or establish visual,
anatomical, or production approval. Validation remains responsible for its
current acceptance thresholds and report contract.
