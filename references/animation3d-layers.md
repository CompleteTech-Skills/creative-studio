# Compose sampled Animation3D bone layers

`scripts/animation3d_layers.py` composes already sampled sparse bone channels on a loaded rig. It consumes a base pose and layer records with their sampled pose channels; it does not load clips, sample tracks, schedule placements, or edit `rig_animation.py`. The layer document shape remains the one defined by `profiles/animation3d-layer.schema.json`.

## Inputs and evaluation order

Call `compose_layers(rig, base_pose, layers, *, effective_weights=None, reference_poses=None)`. Each layer supplies an ID, integer priority, `blend_mode`, mute/solo flags, optional bone mask and a sampled sparse `pose`. `effective_weights` lets the caller supply the effective influence by layer ID; weights are bounded to `[0, 1]`. Without an explicit value, the layer's own weight is used. The composer does not evaluate weight tracks or placement fades. `reference_poses` maps reference pose IDs to pose dictionaries for additive layers.

Muted layers are ignored. When any unmuted layer is soloed, only soloed layers participate. Remaining layers are applied in ascending priority order, retaining input order for equal priorities, so later layers blend over the accumulated pose.

The base pose and samples use the rig pose channel shape: `bones` maps bone IDs to sparse local `translation`, `rotation`, or `scale` channels. Omitted bones and channels remain as they were in the base pose. Inputs are treated as read-only and the result is a new pose.

## Masks

Masks resolve against the loaded skeleton, not role-name prefixes. With `include_descendants`, each included bone selects itself and its actual descendants. Exclusions remove the named bone and its descendants from the selection, even when another included ancestor selected them. Per-bone weights multiply the supplied effective layer weight; bones without an explicit weight use full mask influence. An empty include list selects no bones when a mask is present. Unknown mask IDs are errors rather than silently ignored names.

## Blend modes

`override` blends sampled absolute channels toward the accumulated pose using the effective per-bone weight and the rig's existing pose blend rules. `additive` treats each sample as an offset from that layer's named `reference_pose`, then applies the offset to the accumulated pose using the rig's additive blend math. The named reference pose must be provided and resolve before composition; a missing or unresolved reference is an error. Quaternion interpolation follows the rig's shortest-arc quaternion math, including equivalent opposite quaternion signs.

Zero effective influence is an exact identity: it does not create sparse output entries, normalize values, or otherwise alter the base pose. An unsupported mode, unresolved reference pose, unknown bone target, or malformed sampled channel fails explicitly. `multiply` is declared by the document schema but is not supported by this bone composer.

## Small example

For a character with `root`, `arm`, `hand`, `leg`, and `foot`, use one layer sampling the arm and hand and another sampling the leg and foot. Include `arm` with descendants in the first mask, include `leg` with descendants in the second, and compose both over the same base pose. Only the selected sampled channels change; root and any unrelated channels retain their base values. This proves numeric pose composition on the rig hierarchy, not clip playback, scheduling, skin deformation, rendering, or artistic review.
