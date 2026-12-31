# Camera3D staging QA

`camera3d_staging_qa` provides a read-only staging check for already evaluated
Scene3D samples. It does not evaluate animation, load a scene, edit a Director
shot, or change the input. The scene and camera owners remain responsible for
resolving the sample at its exact shot-local frame and supplying world-space
positions and bounds.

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
must be ordered and finite. Meshes are not inspected. The visibility test checks
the finite segment from camera to subject, with a configurable nonnegative
`sight_radius_m`; an obstacle beyond the subject does not block that sightline.

For dialogue continuity, provide the same ordered pair of actor IDs and their
world positions for each compared cut. The order defines the signed axis, so do
not swap the pair between samples. Camera sides are compared in the horizontal
XZ plane. A camera on the actor axis or coincident actors have no defined side
and are reported as such rather than being assigned an arbitrary sign.

## Findings

`check_staging` returns structured findings. `CAM_OCCLUDED` identifies the
sample frame and obstacle IDs intersecting the sight segment. `CAM_AXIS_CROSS`
identifies the cut where the camera changes sides of the ordered actor axis;
its `objects` identifies that ordered actor pair.
Where a clear alternative exists, the finding includes a tested camera nudge
offset in meters. Treat a nudge as a diagnostic suggestion to review; applying
it is outside this read-only check.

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
findings = check_staging(shots, sight_radius_m=0.0, nudge_m=0.1)
```

The example reads the subject position from the evaluated node. The sample and
actor positions must correspond to the exact `time.frame` and `subframe_ticks`
for each evaluation. Keep the source documents
untouched; the result is a report, not a repair. This check covers box-based
sight segments and horizontal dialogue-axis side changes only. It does not test
mesh intersections or subject volume, and it does not make Director edits or
establish visual approval.
