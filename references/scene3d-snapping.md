# Scene3D grid snapping

`scene3d_snap` adds previewable translation, rotation and scale increments to
the existing `scene3d_graph.SceneGraph` transform service. It changes only the
selected node's authored transform. It does not pick a surface or edit the UI.
Scene3D coordinates use meters, angles use radians in stored transforms, and
the snapping API accepts rotation steps in degrees for convenient grid entry.

## Preview and apply

Use `preview_snap(graph, node_id, *, operation, step, space='local',
origin=(0, 0, 0), axis='z')` to calculate a candidate without changing the
graph. `operation` is `translation`, `rotation` or `scale`. Translation `step`
is a positive distance in scene units and may be a scalar or three-vector;
rotation `step` is a positive number of degrees; scale `step` is a positive
scalar or three-vector of scale grid intervals. `origin` is used only by
translation as the grid origin. `axis` selects `x`, `y` or `z` for rotation.

The preview contains the complete candidate transform and the graph revision
used to calculate it. Local previews store a local TRS transform; world previews
store the candidate world matrix. Apply it with `apply_snap(graph, preview)`.
Application uses `SceneGraph.set_transform` with the preview revision as
`expected_revision`, so edits made after preview cause a conflict instead of
applying a result calculated from an older parent or node transform. A preview
does not reserve the graph or change its revision.

```python
from scene3d_snap import apply_snap, preview_snap

preview = preview_snap(graph, 'prop-1', operation='translation', step=0.25,
                       space='world', origin=(0.0, 0.0, 0.0))
apply_snap(graph, preview)
```

## Coordinate space and rounding

`space` is explicitly either `local` or `world`. Local translation snaps the
node's local position relative to the supplied origin. World translation snaps
its evaluated world position and converts the result back through the parent
transform. Local rotation applies the step about the selected local axis through
the node's pivot/transform center; world rotation uses the selected world axis
through that same center. Rotation preserves translation and scale. Translation
preserves rotation and scale. Scale snapping rounds each positive scale
component to a multiple of the requested increment from zero, preserving
translation and rotation. The existing pivot is kept for every operation.

Values are rounded to the nearest grid multiple. Exact half-step ties round
away from zero, including negative coordinates: for example, `-1.5` steps
snaps to `-2` steps. Repeated snapping is idempotent once a value is on the
grid. Angles are compared modulo a full turn, including values just either
side of the wrap boundary.

## Validation and failure behavior

Preview validates finite values, positive step sizes, the requested operation
and space, and the target node. Locked nodes are refused. Apply validates the
preview revision again through `set_transform`; stale previews fail with a
revision conflict. A world-space candidate that would require an unrepresentable
local shear, reflection or singular transform is refused. Failed preview or
apply leaves the graph unchanged. For representability and pivot matrix
semantics, see [Scene3D contracts](scene3d-contracts.md#coordinates-transforms-and-timing)
and the [Scene3D service](scene3d-service.md#graph-operations).
