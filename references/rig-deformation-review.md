# Inspecting deformation defects

`rig_deformation_review.inspect_deformation(rig, pose=None, *, limit=20)` reports
which edges and triangles changed abnormally in one evaluated native rig pose.
It calls the same `evaluate_deformation` implementation used by the rig tools;
it does not approximate skinning or edit the rig. Measurements use mesh rest
positions and evaluated posed positions, in meters.

```python
from rig_deformation_review import inspect_deformation

report = inspect_deformation(rig, elbow_pose, limit=12)
print(report["totals"])
for edge in report["edges"]:
    print(edge["mesh_id"], edge["vertices"], edge["ratio"], edge["influences"])
```

The result includes `schema_version`, the requested `example_limit`, `totals`,
and bounded `edges` and `triangles` lists. Totals count every inspected item
regardless of the example limit. The edge list combines stretched and
compressed examples, with up to `limit` rows of each kind, ranked
deterministically by severity and then stable mesh and vertex identifiers.
Each edge includes its mesh ID, two local vertex indices, rest and posed
lengths, and a ratio. Ratios materially above one indicate stretch; ratios
materially below one indicate compression. Triangle records identify the mesh
and its three local vertex indices and include rest and posed area.
`totals.collapsed_triangles` counts newly collapsed triangles across the
inspected meshes. A triangle is newly collapsed only when its rest area is
measurable and its posed area meets the existing deformation metric's
degeneracy threshold.

Each edge's `influences` contains endpoint rows. A row identifies the local
`vertex`, lists its influencing `joints` as `{joint_id, weight}` records, and
reports whether that vertex is `locked` when lock data is available. Mesh IDs
are included because vertex indices are local to a mesh. Two meshes may both
have a vertex `0`; those are distinct vertices and are never combined into one
index space. Coincident rest edges have undefined length ratios and are
excluded from stretch and compression examples; their count is available in
`totals.coincident_rest_edges`. Totals and examples describe the supplied pose
only. They do not assign a quality verdict or approval.

Use findings to inspect weights with the existing weight tools. For example,
`python scripts/rig.py weights-inspect --run-dir output/character --mesh elbow
--vertex 14` shows the current weights. Use the existing native weight
correction API to adjust and lock selected vertices. Re-evaluate the same pose
after editing and compare the examples and aggregate `deformation_metrics`
output. The inspection call itself does not change weights, the skeleton, the
pose, or review history.

The measurements flag edge length changes and newly collapsed triangles. They
do not detect self-intersections, determine anatomical correctness, or decide
whether a bend looks acceptable. Joint influences explain the current binding;
they do not prove which weight edit is artistically right. A character artist
must review any correction and its result.
