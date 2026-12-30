# Offline screen-space ambient occlusion preview

`cinematics3d_occlusion` computes an inspectable, approximate occlusion factor
from already decoded and validated Euclidean camera-distance depth, canonical
world-normal, and visibility passes. It is a bounded CPU preview for review and
experimentation; it does not add AO to the renderer or establish renderer
support. The factor is returned separately so a caller can inspect or
deliberately composite it.

## Inputs and behavior

Call `apply_ao_preview(effect, layout, buffers, camera_world, projection,
visibility='visibility', lighting_occluded=False)`. `effect` is the registered
`ambient-occlusion` effect document, `layout` and `buffers` use
`cinematics3d_passes.validate_passes`' contract, and the two camera arguments
are the Camera3D 4×4 world and projection matrices. The required layout names
are `depth`, `normal`, and the named visibility matte; their channels are one
depth channel, three world-normal channels, and one coverage channel. The
function returns a separate H×W float64 occlusion-factor array in [0, 1].

The adapter consumes existing cinematic pass buffers and the native Camera3D
world and projection matrices. For each covered pixel it uses Camera3D
unprojection to obtain the pixel's view ray, then places the surface point at
the supplied Euclidean distance in meters along that ray. This distinction is
important away from the image center: the depth pass is radial camera distance,
not camera-space Z or normalized device depth. Normals are canonical-world unit
vectors and are compared in that space.

Only nearby covered samples within the AO effect's registered `distance_m`
contribute. `strength` controls the amount of attenuation, and the deterministic
sample pattern has a fixed upper bound on work per pixel. Uncovered pixels are
returned as neutral factor 1. The input pass channels are snapshotted through
the existing validation path; the preview never writes to their source buffers.
Pass dimensions, camera identity, frame, and view layer must agree, and invalid
or incomplete layouts fail instead of silently fabricating a pass.

AO is an approximation and must be explicitly allowed by the caller. The
adapter also requires the caller to identify whether its lighting already
contains AO; it rejects application over lighting marked as already occluded.
For a safe workflow, inspect the factor independently and apply it once to
lighting that has no AO contribution. Do not multiply it into a beauty pass
that already contains native AO or otherwise bake the same occlusion twice.

## Limits

Screen-space AO only sees surfaces represented by the current depth and normal
passes. It cannot infer hidden geometry, so occluders behind visible surfaces,
outside the frame, or missing from a pass do not contribute. At silhouettes and
image edges, the neighborhood is incomplete and can produce halos or missing
darkening. Thin geometry, depth discontinuities, finite sampling, and
resolution can also cause noise, bias, or unstable detail. The result is a
preview factor, not a physically based visibility estimate and not visual
approval.

Native renderer AO, shadow catchers, and renderer-specific pass behavior remain
open. No Blender or other renderer execution is implied; real backend
compatibility and rendered verification require the native rendering lane.
