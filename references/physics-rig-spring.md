# Rig driven spring chains

[`physics_rig_spring.py`](../scripts/physics_rig_spring.py) adapts evaluated
character motion to the anchored chain solver in
[`physics_spring_chain.py`](../scripts/physics_spring_chain.py). It samples a
named bone at evenly spaced clip times, evaluates the animation and final
forward kinematics, transforms a bone-local attachment offset to world space,
and supplies those positions as the chain roots. The chain is a secondary
simulation: its result never changes the rig pose that drives it.

## Inputs and units

The adapter takes the rig, a clip reference, a bone identifier, a local
attachment offset, a finite time range and sample count, rest-segment vectors,
and the spring solver settings. Rig translations, attachment offsets, rest
segments and resulting positions are in the rig's canonical world space and
meters. Clip times and the solver frame rate are in seconds and frames per
second; stiffness is s⁻², drag and damping are s⁻¹, maximum bend is radians,
and gravity is m/s². The spring solver's root positions are world-space
positions and its returned chain positions use that same space.

The selected bone must exist in the rig and the requested time range must be
covered by the clip. Sampling is bounded by the adapter's maximum sample count
and by the spring solver's own frame, segment and integration-work limits. The
even time step must equal the solver's `1 / fps` step so clip sampling and
spring integration share the same clock.
Malformed or non-finite inputs, incompatible time spans, missing bones and
requests beyond those bounds are rejected.

## Evaluation and identity

At each requested time, the adapter calls the rig animation evaluator and
computes final FK before resolving the attachment. This includes the evaluated
parent transforms and bone rotation, so an offset follows a moving or rotating
parent. The complete sampled root sequence is passed to `solve_chain`; the
solver's root output remains exactly the supplied attachment positions.

The result records enough input identity to distinguish evaluations: rig and
clip identity, selected bone and local attachment offset, time grid, rest
segments, and solver inputs. A change to upstream rig or clip motion therefore
changes the sampled driver data and invalidates reuse of the old result. The
adapter does not claim to schedule that invalidation in a scene system.

## Coupling boundary

This is one-way motion transfer from animation to a spring chain. Feeding a
chain result back into the driving rig pose is rejected because that would
create unsupported feedback. The adapter does not schedule scene systems,
resolve rigid contacts, render output, or implement two-way dynamics. Solver
response and downstream bake scheduling remain separate concerns.
