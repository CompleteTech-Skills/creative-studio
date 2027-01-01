# Camera targets, framing and focus

`scripts/camera3d_constraints.py` aims, frames and focuses a Camera3D camera on things in a
Scene3D scene, and follows them. `scripts/camera3d_scene_adapter.py` reads where those things
are. Both need the optional rig environment (`requirements-rig.txt`). They only calculate: they
render nothing and change no document, and the camera they return is not an artistic approval.

Coordinates are canonical: meters, +Y up, camera-local -Z forward. Positions may be up to
1,000 km from the origin. Every failure is a `RigError` with a code.

```python
from camera3d_constraints import calculate_focus_distance, frame_subject
from camera3d_scene_adapter import SceneTargets

targets = SceneTargets.from_scene(scene, scene_path='scenes/office.json', scene_bytes=raw)
hero = targets.resolve(hero_target)                       # a camera3d-target document
framed = frame_subject(camera_world, optics, render, [hero], safe_rect=[.1, .1, .9, .9])
focus = calculate_focus_distance(framed['world_matrix'], [hero])['distance_m']
```

## Targets

`SceneTargets` belongs to one exact scene file: a target document that names another path or
SHA-256 is refused. Without `scene_bytes` the hash is that of the scene's canonical form.

| Source | Use |
| --- | --- |
| `SceneTargets.from_scene(scene)` | A scene without animation or prefabs |
| `SceneTargets.from_graph(graph)` | The base pose of a `SceneGraph`, which also knows the bounds of assets |
| `SceneTargets(scene, evaluation['nodes'], ...)` | One frame of `scene3d_evaluate.evaluate_scene` |

- **Position:** the origin of the node, bone or socket plus `offset_m`. The offset is in world
  axes for space `world`, and otherwise in the axes and scale of the target.
- **Bounds:** the world box of the node with its children. `offset_m` does not move it.
- **Bones and sockets:** pass `rigs={node: (rig, pose)}`. They have no bounds, so they can be
  aimed at, focused on and followed. To frame a face, give a node bounds of that size.
- **Animated characters:** without `sample_geometry=True` the evaluated box is that of the bind
  pose. It is left out, and framing refuses the target.

## Functions

- **`look_at_world`** turns the camera to a point. When the view is parallel to `up` the picture
  has no natural top: it becomes the world axis furthest from the view, X first, and
  `pole_fallback` is true. For a top-down shot, choose the top yourself, such as `up=[0, 0, -1]`.
- **`calculate_focus_distance`** measures along the view axis, as lenses and Blender do. For
  several targets it is the weighted mean, which can leave each of them soft.
- **`rack_focus`** gives the distance at 0..1 of a focus pull, linear or smoothstep in meters.
- **`frame_subject`** turns the camera toward the group and fits all corners of its boxes into
  the safe area. A perspective camera moves and keeps its lens. An orthographic camera keeps
  its distance, if the range allows it, and changes its height. `limited_by` says what stopped
  a closer view: `safe-area`, `distance-range` or `near-clip`.
- **`inspect_framing`** reports where the boxes are in the picture and which edges or clip
  planes they pass, for any camera.
- **`track_subject`** puts the camera at an offset from the target, in world axes. It keeps no
  history, so any frame can be calculated alone.

`safe_rect` and `projected_rect` are `[left, top, right, bottom]` in fractions of the delivered
picture, from its top left. Overscan is a border around that picture and does not count. In a
file that includes the border, a fraction `f` is at `0.5 + (f - 0.5) / overscan`.

A box is larger than the thing inside it, so a round or slanted subject ends up a little
smaller than the safe area. Nothing here checks whether another object is in the way.

## Constraint documents

`evaluate_camera_constraints(world, optics, render, constraints, resolve_target)` applies
`camera3d-constraint` documents in order of `priority`, then `id`. For files, load the
registry and let it resolve the references:

```python
documents = load_registry(root, registry)                 # camera3d_contracts, checks every hash
result = evaluate_camera_constraints(world, optics, render, constraints, targets.resolver(documents))
```

After the last one, each constraint is measured again on the finished camera:

| Status | Meaning |
| --- | --- |
| `satisfied` | Weight 1, and it holds for the finished camera |
| `overridden` | Weight 1, and a later constraint moved the camera away from it |
| `blended` | Weight between 0 and 1: the camera went that share of the way. `holds` says whether the goal is met anyway |
| `skipped` | Weight 0 |
| `unsatisfied` | The goal could not be calculated, or a collision was found |

`failure: reject` raises an error for `overridden` and `unsatisfied`. `warn` only reports them,
which suits a base aim that later constraints may change. Put `focus` after everything that
moves the camera.

- `distance_range_m` is the camera distance for `frame` and the focus range for `focus`.
- `focus` sets the distance only. It does not switch depth of field on, and it refuses a target
  that is no further away than the focal length.
- `collision` needs a `collision(world, radius_m)` function that returns `{'clear': bool}`. It is
  asked once, about the finished camera, and any weight above 0 counts as 1. Without the
  function the constraint is `unsatisfied`. A check of the way between two positions does not
  exist yet.

The result has the world, view and projection matrices, the optics, the resolved targets, the
diagnostics and a SHA-256 of all of it. The same input gives the same hash on one machine.
Another processor or NumPy build can differ in the last digit, and so in the hash.
