# Resolving a static Camera3D shot

`camera3d_shot_binding.resolve_shot` resolves a version-pinned 3D shot against
the verified resources in a registry. It verifies the registry and applies
binding transform and optics overrides to copies, so two shots can share one
camera resource without changing that camera or one another. The
result is a validated `camera3d-evaluated` record with world, view and
projection matrices from `camera3d_math`.

For example, after loading a registry and its shot and binding documents:

```python
from camera3d_shot_binding import resolve_shot

root = "examples/camera3d"
shot_ref = next(
    ref for ref in registry["resources"]
    if ref["kind"] == "camera3d-shot" and ref["id"] == "establishing"
)
evaluated = resolve_shot(root, registry, shot_ref)
print(evaluated["camera"]["version"], evaluated["projection_matrix"])
```

For an unparented camera, no evaluated scene is needed. A camera with a
scene/node parent requires `evaluated_scene` in this form:

```python
evaluated_scene = {
    "scene": scene_ref,
    "node_transforms": {"camera-mount": evaluated_node_world_matrix},
}
evaluated = resolve_shot(root, registry, shot_ref, evaluated_scene=evaluated_scene)
```

The scene reference and node transform must match the camera's declared parent;
resolution fails if either is absent or belongs to another scene. The resolver
accepts static inputs only:
legacy pixel-space shots and active rigs, animation or constraints are rejected
explicitly. It does not author presets, track targets or adapt matrices to a
renderer. Projection landmarks can be checked with `camera3d_math.project`.
