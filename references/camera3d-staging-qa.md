# Camera3D staging QA

`camera3d_staging_qa` provides a read-only staging check for already evaluated
Scene3D samples. It does not evaluate animation, load a scene, edit a Director
shot, or change the input. The scene and camera owners remain responsible for
resolving the sample at its exact shot-local frame and supplying world-space
positions, bounds and any mesh vertices.

## Inputs and coordinate space

Use the evaluated camera world transform and the subject's evaluated world
position for each sample. For the node lookup, `evaluated` combines the
Camera3D evaluated fields with the corresponding evaluated Scene3D `nodes`
mapping. `scene_shot` can read the subject position directly from
`evaluated["nodes"][subject_id]["world_matrix"]`; supply `subject_world` when
the subject position comes from another resolved source.

Camera3D and Scene3D use right-handed, Y-up world coordinates in meters: +X is
right, +Y is up and +Z is character forward;
camera view points along local −Z. Keep the sample's exact frame identity,
including subframe ticks, when assembling a shot. The checker preserves that
identity in each finding.

Pass obstacles explicitly as stable IDs paired with their world-space axis
aligned bounds (`minimum` and `maximum`, each `[x, y, z]` in meters). Bounds
must be ordered and finite. A box alone represents a solid obstacle. The
visibility test checks the finite segment from camera to subject, with a
configurable nonnegative `sight_radius_m`. A closest point only at the subject
endpoint is excluded, so an obstacle beyond the subject does not block the view.

An optional nonnegative `subject_radius_m` on `check_staging` checks a bounded
fan of sightlines across the apparent subject in addition to the center ray.
The fan is deterministic, includes the center, and samples offsets across the
subject's apparent extent. These samples approximate the subject's silhouette.
Omit the radius to retain the legacy
center-only check. Choose a radius that represents the subject's half-width
(for example, at least `0.30` m for a `0.66` m-wide torso). Every fan sample is
checked against every supplied obstacle.

For dialogue continuity, provide the same ordered pair of actor IDs and their
world positions for each compared cut. The order defines the signed axis, so do
not swap the pair between samples. Camera sides are compared in the horizontal
XZ plane. A camera on the actor axis or coincident actors have no defined side
and are reported as such rather than being assigned an arbitrary sign.

## Optional triangle obstacles

Add a `mesh` to an obstacle when its box encloses open space. The example
below represents two door jambs at Z = −5 m. From the origin looking at
`[0, 0, -10]`, the center ray passes through the opening. A sight radius of
0.10 m touches the right jamb and reports `CAM_OCCLUDED`.

```python
obstacles = {
    "door": {
        "minimum": [-4, -4, -5],
        "maximum": [4, 4, -5],
        "mesh": {
            "vertices": [
                [-4, -4, -5], [-1, -4, -5], [-1, 4, -5], [-4, 4, -5],
                [0.1, -4, -5], [4, -4, -5], [4, 4, -5], [0.1, 4, -5],
            ],
            "triangles": [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        },
    },
}
```

Pass this mapping to `scene_shot` as `obstacles`. Supply nonempty lists or
tuples. Each vertex must be a finite world-space XYZ triple inside the bounds.
Each triangle must contain three zero-based integer indices into the vertex
list and have nonzero area. Both windings block equally.

The box filters distant candidates. For each remaining mesh, the checker uses
the shortest distance from the sight segment to each triangle surface,
including face interiors, edges and vertices. Tangency counts, including for
parallel segments. The center, subject samples and proposed camera offsets
for both occlusion and dialogue cuts use the same geometry.

`scene_shot` accepts up to 100,000 vertices and 100,000 triangles in total.
`check_staging` applies those limits across all supplied shots, counting each
occurrence, and reserves at most 4,000,000 segment-to-triangle tests before
checking visibility. For each shot, multiply the triangle count by the number
of sightlines (one or nine) and by the number of camera positions. This
includes the original position and, when nudges are enabled, up to 100 steps
in each of 26 directions plus two directions for shots with a dialogue pair.
This conservative estimate assumes every box passes. Set `nudge_m=0` to check
only the supplied camera positions. Invalid geometry or excess work raises
`ValueError` naming the obstacle before visibility checks begin.

## Findings

`check_staging` returns structured findings. `CAM_OCCLUDED` identifies the
sample frame and obstacle IDs intersecting one or more sightlines. A proposed
`nudge_m` is rechecked across the same fan and all obstacles. If the bounded
search cannot find a fully clear offset, the finding reports residual grazing
explicitly; an unsuccessful offset is never described as clear. `CAM_AXIS_CROSS`
identifies the cut where the camera changes sides of the ordered actor axis;
its `objects` identifies that ordered actor pair.
Where a clear alternative exists, the finding includes a tested camera nudge
offset in meters and marks its status clear. Treat it as a diagnostic
suggestion to review; applying it is outside this read-only check.

`scene_shot` can also carry optional Camera3D projection data through
`camera_projection`, including the evaluated `projection_matrix`. When
supplied, the translated camera is tested with its original orientation. If
the subject leaves its frustum, the checker emits `CAM_SUBJECT_OFFSCREEN`. A
`suggested_rotation`, when present, is a separate look-at quaternion for the
translated camera; it does not change the tested translation or suppress an
offscreen finding. Without projection data, frustum exit is not evaluated.

`scene_shot` packages one evaluated sample and its staging inputs. Build a list
of these records in cut order and pass it to `check_staging`:

```python
from camera3d_staging_qa import check_staging, scene_shot

shots = [
    scene_shot(
        sample,
        subject_id="actor_a",
        obstacles={"wall": {"minimum": [-1, 0, -2], "maximum": [1, 2, -1]}},
        actors={"actor_a": actor_a_world, "actor_b": actor_b_world},
        dialogue_pair=("actor_a", "actor_b"),
    )
    for sample, actor_a_world, actor_b_world in resolved_samples
]
findings = check_staging(shots, sight_radius_m=0.0, nudge_m=0.1,
                         subject_radius_m=0.33)
```

The example reads the subject position from the evaluated node. The sample and
actor positions must correspond to the exact `time.frame` and `subframe_ticks`
for each evaluation. Keep the source documents
untouched. The checker reports visibility, optional projection-based frustum
exits and horizontal dialogue-axis side changes. It does not load meshes,
render, test the complete subject volume, make Director edits or establish
visual approval.
