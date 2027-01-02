# Local rig pose inspector

The editor3d rig inspector is a Python adapter for a verified local rig. Open
it with `RigPoseInspector.open(reference, root, pose=None)`. It resolves the
editor rig reference through `editor3d_adapters.verify_native_reference` and
loads the native rig with `rig_models.load_rig` before exposing a hierarchy.
An editor binding or matching filename alone does not establish rig identity.
Keep the rig's source files available under the supplied local root so the
native loader can verify and load its geometry, weights, skeleton and morphs.

## Workflow

Call `snapshot()` to get a stable parent/child hierarchy, bone IDs, local and
evaluated transforms, constraints and their status, and morph channels grouped
by mesh ID. Morph names are scoped to their mesh: two meshes can each expose a
channel named `smile` without one replacing the other. A capability that the
rig cannot provide is reported as disabled with a reason; an absent constraint,
control or mirror partner is not presented as an editable control.

Pose changes go through `animation3d_poses`. Use the inspector's edit, reset
and mirror operations rather than modifying the loaded rig or writing channels
directly. Pass the source and pose SHA-256 values from the current snapshot as
the expected identities when applying an edit. Bone locks remain in force for
edits and reset. Mirroring requires explicit approval and valid declared or
supplied partner mappings. If the mapping or result is invalid, the operation
fails and the current pose is left intact.

Save an edit outside the rig source directory with the native pose saver. This
writes a validated pose document; it does not rewrite the source rig or its manifest.
Reload that file against the same rig to inspect the saved result. If the
source or pose identity has changed, reload the rig or pose and reapply the
edit instead of applying it to stale state.

## Scope and limits

This workflow inspects and edits local rig poses only. It does not provide a
browser panel, general scene editing, project history, command dispatch,
animation timeline authoring, or a remote asset service. Rig loading and pose
validation establish native contract and data consistency; they do not prove
that a rig is artistically correct or approved for production. The Python
workflow does not substitute for an external DCC review or a visual review of
the asset.

The inspector reports evaluated hierarchy and deformation data available from
the rig's native forward-kinematics and skinning implementations. It does not
claim a Blender, FreeCAD or OpenSCAD round trip. Coordinate conventions,
constraints, morph ranges, source verification and pose file safety remain
owned by the native rig modules.
