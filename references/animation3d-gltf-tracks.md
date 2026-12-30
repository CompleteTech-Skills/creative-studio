# Animation3D bone tracks in native glTF

`animation3d_gltf_tracks` adapts a validated, standalone Animation3D clip to
the existing native rig glTF exporter. It resolves each enabled bone channel
through `TargetRegistry`, then returns a detached `RigAsset` containing the
compiled native clip, ready for `rig_gltf.export_gltf(..., bake=False)`. This
adapter does not replace rig serialization or modify glTF import behavior.

## Supported subset

The adapter accepts local bone `translation`, `rotation` and `scale` channels
that resolve against one exact saved native rig. Registry resolution checks
the saved `rig.json` hash and identity, and confirms that each bone exists. A
clip's rig binding and skeleton signature must identify that same rig.
Enabled channels are compiled; disabled channels do not become native
animation channels. The returned rig is detached from the input rig and clip,
and contains the compiled clip in its native `clips` mapping.

Frame positions, including subframes, are converted from the clip's rational
frames-per-second clock to glTF seconds. The conversion is done per key from
the exact rational frame position, without accumulating floating-point frame
steps. A conversion is rejected when distinct key times collapse to the same
float32 time value, as glTF animation input accessors use float32.

| Animation3D interpolation | Native glTF interpolation | Notes |
| --- | --- | --- |
| `step` | `STEP` | Values remain held until the next key. |
| `linear` | `LINEAR` | Translation and scale are linear; rotation uses glTF quaternion interpolation. |
| `quaternion-slerp` | `LINEAR` | Used for quaternion rotation, preserving shortest-arc quaternion SLERP semantics. |
| `hermite` | `CUBICSPLINE` | Incoming and outgoing tangents are reordered into glTF's in-tangent, value, out-tangent layout. Tangents are scaled from value per frame to value per second. |

One native sampler has one interpolation mode. A segment sequence that mixes
modes within a channel is rejected rather than silently changing its meaning.
Quaternion values and cubic quaternion tangents follow the existing native
rig exporter conventions. The adapter compiles channel data only; it does not
evaluate constraints or bake a solved pose.

## Use

Validate the standalone clip with the Animation3D contracts and registry, then
compile it for the exact loaded rig and export the returned detached rig:

```python
from animation3d_gltf_tracks import compile_clip
from rig_gltf import export_gltf

compiled_rig = compile_clip(animation3d_clip, registry, loaded_rig)
export_gltf(compiled_rig, 'animated.glb', bake=False)
```

The original Animation3D document remains the source of truth.

## Explicit rejection and limits

Compilation fails with a structured `RigError` when a target cannot be
resolved, a target is not a bone transform channel, the registered rig is
stale or does not match the saved rig, or a target channel is duplicated.
Unsupported clip features are rejected explicitly, including enabled morph
channels, events, contacts, root-motion behavior, and clip features that the
native exporter cannot represent. World- and parent-space channels are
rejected because glTF joint channels are local. Invalid channel data, mixed
interpolation modes and float32 time collisions also fail instead of being
approximated.

The supported output is limited to native glTF joint translation, rotation
and scale channels. It does not include morph animation, scene/object/camera/
light/material animation, clip events or contacts, root-motion extraction,
state-machine execution, retargeting, IK, constraint solving or baking.
Passing `bake=False` preserves authored native channels; it does not make
constraints portable or claim that any constraint was baked. A successful
local export or unit test does not establish external viewer interoperability,
render quality or artistic approval.
