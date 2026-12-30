# Animation3D numerical blend trees

`animation3d_blend_tree` exposes `blend_speed(children, speed)` and
`blend_direction(children, triangles, direction)`. Both compute clip
influences from caller-owned samples. They do not load clips, keep a registry,
store a tree, advance a state machine or
sample a rig by itself. Pass explicit clip references, their sample coordinates
and the query coordinate each time. This keeps asset identity and playback
ownership with the existing Animation3D and rig APIs.

## One-dimensional speed blend

A 1D tree associates each clip reference with one finite, distinct speed sample.
At an exact sample the corresponding clip receives weight 1. Between adjacent
samples, the two bracketing clips receive linear weights that sum to 1. Queries
outside the sampled interval use the nearest endpoint. The result is an
order-independent, normalized list of `{clip, influence, local_time}` records.

## Two-dimensional directional blend

A 2D tree associates each clip reference with one finite direction coordinate
in the plane and an explicit triangle layout over those coordinates. In a
triangle, barycentric interpolation produces the three vertex weights. On a
shared edge, the opposite vertex has weight zero, so both neighboring triangles
give the same edge result. An exact vertex returns that vertex's clip alone.

Outside the triangle boundary, the query is projected to the nearest point on
the triangle mesh boundary and interpolated there. Thus the returned influence
remains normalized and does not extrapolate to negative weights. The caller
supplies the layout; the evaluator does not triangulate, reorder clip identities
or infer a locomotion model.

## Shared locomotion phase

Each clip sample includes its cycle duration. The evaluator returns a local
sample time for each influence by applying the common normalized locomotion
phase to that clip's own cycle duration. Clips with different cycle lengths
therefore reach the same relative point in their cycles while retaining
different local times. This is time mapping only; it does not blend joint
channels or guarantee foot contact, root-motion continuity or a visually smooth
transition.

For motion inspection, use the returned influences and local times to sample
the corresponding clips through their existing sampler, then combine the
sampled translations with the influence weights. Such a numerical example can
demonstrate the interpolation but is not a rendered or artist-approved result.

## Input bounds and errors

The evaluator bounds the number of samples. It rejects empty or oversized
inputs, repeated clip references or coordinates, nonfinite values, nonpositive
cycle durations, malformed triangle indices, duplicate or invalid triangles,
and layouts with degenerate triangles, nonmanifold edges or overlapping faces. These
checks prevent unstable normalization and ambiguous interpolation. Callers
should catch the module's `RigError` diagnostics at their existing Animation3D
error boundary.

This is a stateless numerical helper. It does not add a persistent format,
second clip registry, controller, state machine, renderer or external asset
access. Local unit tests establish the math and validation behavior only; they
do not establish a production clip workflow, rendered motion, visual review or
approval.
