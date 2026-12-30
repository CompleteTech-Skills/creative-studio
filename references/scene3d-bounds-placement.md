# Scene3D placement from evaluated bounds

`scene3d_bounds_placement.align_bounds` places one node's evaluated subtree
against another node's evaluated subtree. It supports platform placement and
row alignment while keeping authored geometry and the existing transform
representation intact.

```python
from scene3d_bounds_placement import align_bounds

result = align_bounds(
    graph,
    "prop", "platform",
    axes=("x", "y", "z"),
    moving_face="minimum", target_face="maximum",
    offsets=(0.0, 0.0, 0.02),
    obstacles=("wall", "neighbor"), clearance=0.01,
    expected_revision=graph.revision,
)
```

`identifier` and `target` are node IDs. Each node contributes its evaluated
world-space subtree bounds, so a group includes bounds from its descendants.
The existing `SceneGraph` evaluator supplies authored base-pose bounds; animated
frame bounds require the animation evaluator's separate results.
`axes` is a nonempty subset of `x`, `y` and `z`. `moving_face` and `target_face`
select `minimum`, `center` or `maximum`; the selected faces are aligned on every
chosen axis. `offsets` contains signed meter offsets in world X/Y/Z order. A
positive component moves the selected face in the positive world direction; a
negative component moves it in the opposite direction. Unselected axes do not
move as part of the alignment.

Obstacle IDs are checked against the placed subtree. The bounded clearance
check measures the resulting world-AABB gaps from the placed subtree to each
specified obstacle. The gap is the Euclidean distance between disjoint AABBs;
overlapping or touching boxes have a zero gap. Up to 128 distinct obstacles are
checked in one call. A successful result reports measured gaps and an empty
`blockers` list. When clearance cannot be met, `RigError.report` includes
`blocking_ids`, `obstacle_gaps` and `required_clearance`; the edit is rejected
and the graph document and revision stay unchanged. The
same atomic rejection applies to missing bounds, target dependence on the moved
subtree, invalid inputs and a stale `expected_revision`.

The helper computes the translation from current evaluated bounds, constructs
the requested world transform, and applies it through `set_transform` in world
space. Rotation and scale are retained. The helper evaluates the result again
and returns the measured placed and target bounds along with the obstacle
clearance results; consumers can use these measurements as the placement
receipt. A successful edit advances the graph revision once.

## Bounds approximation

Bounds are conservative world axis-aligned boxes (AABBs). A rotated box is
transformed by evaluating its corners and enclosing those points in a world
AABB. Aggregated subtree bounds enclose each descendant's evaluated bounds.
This may include empty space around rotated or irregular geometry. The
clearance result is consequently a conservative box test, not an exact surface
distance or mesh collision result. Triangle collision detection and automatic
mesh repair are outside this interface.

## Contract evidence

`tests/test_scene3d_bounds_placement.py` covers nonzero/offset origins, nested
groups, rotated bounds, minimum/center/maximum face choices and signed offsets,
exact touching, positive clearance, obstacle blockers, final measurements after reevaluation,
missing bounds, self-dependent targets, stale revisions and rejection without
graph mutation. These tests establish the SceneGraph contract; they do not
establish rendered appearance or production approval.
