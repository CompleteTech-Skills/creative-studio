# Scene3D character identity material check

`scene3d_identity_materials.check_identity_materials(frame, character,
target_mapping, binding, registry)` checks one already evaluated Scene3D frame.
`character` must exactly match the identity in the LookDev binding. Each explicit
`target_mapping` record supplies `object_id`, evaluated `node_id`, the exact
`asset` document, and an exact `baseline_material` reference for a slot with no
override. The checker does not infer anatomy or guess material slots.

The checker calls `scene3d_materials.project_material_slots`, which applies
named-slot precedence over the `default` override, and resolves exact frame
pins with `scene3d_evaluate.resolve_materials`. It then checks each mapped
primitive and named slot with `lookdev_styles.validate_identity_material`.
Missing targets, unbound targets, verified matches, and protected changes have
distinct per-target statuses. A protected change includes the semantic slot,
frame, and baseline and resolved material identities. Changes to unprotected
fields, such as roughness when only color is protected, can pass. A baseline
pin must be supplied and match the binding when no override exists.

The check reads shared material resources without editing them. It does not
compare rendered pixels, choose slots automatically, render a frame, or grant
review approval. See [`lookdev_styles`](lookdev-styles.md) for the identity
binding and protected field contract.
