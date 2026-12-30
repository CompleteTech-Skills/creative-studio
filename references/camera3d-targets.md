# Camera3D target resolution

Camera3D target documents identify a node in one immutable Scene3D reference and
may name a bone or socket attachment. Resolution consumes that validated target,
the exact bound Scene3D frame, and any evaluated rig pose needed by an attachment.
It is a pure per-sample operation: it does not load scenes, evaluate animation,
cache a previous result, or alter a document. Callers provide the same frame
snapshot they use for the camera and must evaluate each requested time from its
own inputs. Evaluating frames out of order or repeating a frame therefore cannot
change the result.

## Inputs and scene pin

The target's `scene` reference must match the supplied frame's scene reference in
all fields, including ID, version, path, kind and content hash. A mismatch is an
error; node IDs from a different pinned scene are never looked up in the supplied
frame. The target node must exist in that frame. Its world transform is composed
from its evaluated parent and local transforms using the Scene3D/rig convention
(column vectors, `parent_world @ local`, right-handed Y-up meters).

The target's `space` declares what transform receives `offset_m`:

- `world`: add the offset directly in canonical world axes.
- `node`: rotate the offset by the evaluated target node orientation, then add it
to the node's world position.
- `socket`: resolve the named socket on its actual owning scene node, compose the
  socket's local transform with that owner's evaluated world transform, then
  rotate and add the offset in the resulting socket frame. The target node is
  not assumed to own the socket.
- `bone`: resolve the named bone in the supplied evaluated rig pose, convert its
  transform explicitly from the rig's declared coordinate basis to canonical
  Camera3D world coordinates, then apply the offset in that bone frame.

For bone targets, the supplied pose must correspond to the frame's rig and exact
sample. The resolver does not substitute a rest pose, infer a missing conversion,
or use a stale pose. Missing nodes, sockets, owners, bones, pose data or invalid
transforms fail resolution with a diagnostic. These errors are distinct from a
valid point that happens to coincide with the camera.

## Look-at behavior

Use `camera3d_math.look_at` for ordinary directions. Camera3D world space is
right-handed, +Y up, and camera-local -Z is forward. A target point equal to the
camera position has no direction: report a coincident-target result and do not
reuse a previous direction or manufacture one.

When the requested up vector is parallel to the camera-to-target direction,
choose a deterministic fallback up axis. Use canonical +X as fallback when the
requested up is parallel to +Y or -Y; use canonical +Y otherwise. Then build the
look-at orientation with the normal right-handed basis. The fallback depends
only on the supplied direction and requested up vector, so vertical targets in
both directions and repeated evaluations produce stable orientations. Callers
may expose whether fallback was used in their resolution report.

## Limits

Target resolution supplies a point and look-at orientation only. It does not
solve framing, focus, collision, path rigs, lens animation, scene persistence,
rendering, or production camera approval. The reference math and contract tests
establish deterministic coordinate behavior; they do not establish Blender or
other renderer parity.
