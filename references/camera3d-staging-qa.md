# Camera staging checks

`scripts/camera3d_staging_qa.py` checks a multi-shot sequence for two staging mistakes:

| Warning | Meaning |
| --- | --- |
| `CAM_OCCLUDED` | An obstacle comes between the camera and its subject. |
| `CAM_AXIS_CROSS` | A cut moves the camera to the other side of the line between two actors (the 180-degree rule), so they swap screen sides. |

It needs the optional rig environment (`requirements-rig.txt`). It calculates geometry
only: it renders nothing, changes no document and does not judge framing or composition.

```python
from camera3d_staging_qa import check_staging, scene_shot

pair = ['hero', 'guard']
report = check_staging([
    scene_shot('my-project', 'office', 'wide', subject='hero', subject_offset_m=[0, 1.6, 0], line=pair),
    scene_shot('my-project', 'office', 'on-guard', subject='guard', subject_offset_m=[0, 1.6, 0], line=pair),
])
for warning in report['warnings']:
    print(warning['code'], warning['shot'], warning['frame'], warning['nudge_m'])
```

## Reading a Scene3D shot

`scene_shot(project, scene, shot, subject=...)` evaluates a shot of a project directory
or of a bundle from `load_project`, and returns one shot record.

- **Subject:** `subject` is a node and `subject_offset_m` a point in its space. The origin
  of a character is usually on the floor, so give the height of the eyes.
- **Line:** `line` names the two actors of a dialogue shot. Leave it out for an insert.
- **Obstacles:** every visible solid node counts with its own box, turned with the node.
  The subject and the `ignore` nodes are left out together with their descendants. Ignore
  the character when `subject` is a locator inside it, and ignore glass.
- **Openings:** a box has no doorway. Pass a `scene3d_geometry.Mesh` in the node's space
  with `meshes={'door-wall': mesh}` to test the real triangles.
- **Animated characters:** they need `sample_geometry=True`, and then count with the world
  box of each deformed frame. The subject point follows the node, not the clip.
- **Frames:** all are checked. `frame_step` skips some, but always keeps the last one.
- **Camera3D:** `cameras` replaces the shot's camera with `camera3d-evaluated` records for
  whole frames of the same scene, frame rate and length. Only their frames are checked.

A solid node with unknown bounds is refused, never skipped.

## Shot records

`check_staging` also takes records from another source, in cutting order. Each one is
`{id, line, samples}`, where `line` is null or two actor names. Each sample is one frame:

| Field | Value |
| --- | --- |
| `frame` | Integer, increasing within the shot |
| `world_matrix`, `projection` | Rigid camera matrix, and `perspective` or `orthographic` |
| `subject_m` | World position the camera must see |
| `line_m` | World positions of the two actors, or null without a line |
| `obstacles` | `{id, minimum, maximum}` world boxes, or `{id, vertices_m, triangles}` world meshes |

## Rules

- **Sight line:** a capsule with radius `sight_radius_m` (0.05) from the camera to the
  subject must touch no surface. Its round ends count too, so a camera or subject closer
  than the radius to a wall is reported. An orthographic view uses the parallel ray to
  the subject.
- **Surfaces, not volumes:** a box or closed mesh around both the camera and the subject,
  such as a room, hides nothing.
- **Axis:** the vertical plane through both actors. The sign of
  `dot(cross(+Y, second - first), camera - middle)` gives the side, with the actors sorted
  by name. The last sample of one shot is compared with the first of the next, so a camera
  that visibly moves across the line sets the new side.
- **Neutral:** a camera within `neutral_angle_rad` (2 degrees) of the plane takes no side,
  and the shot after it may take either.
- **Not compared:** a cut to or from a shot without a line, with other actors, or with one
  actor directly above the other.

## Report

`ok` is true without warnings. Each warning has the `code`, `shot`, exact `frame`, a
`message` and `nudge_m`. `CAM_OCCLUDED` covers one unbroken run of blocked samples up to
`last_frame` and lists the `obstacles`. `CAM_AXIS_CROSS` adds the `line`, `previous_shot`
and `previous_frame`. `cuts` says for every cut whether the axis was `kept`, `crossed`,
`neutral` or `not-compared`. `shots` gives the signed angle off the axis at both ends.

`nudge_m` is a world offset to add to the camera position during the whole shot. Aim a
perspective camera at its subject again afterwards.

- For a crossed axis it mirrors the camera to the other side of the line.
- For a blocked view it is the shortest offset that works out of nine directions (sideways,
  up, closer and between) in 30 steps up to `max_nudge_m` (3). It keeps at least half the
  distance to the subject. If the axis is crossed too, it starts from the mirrored place.
- Suggestions build on each other. When one shot is on the wrong side, the cuts into and
  out of it are both reported, and the second gets `[0, 0, 0]` because the first
  suggestion already repairs it.
- Every offset was tested on every sample of its shot. Applying all of them gives a
  sequence without warnings under the same settings.
- It is null when no tested offset repairs the whole shot, and for an orthographic
  camera on the wrong side, which has to turn around instead.

An offset is a starting point, not a composition: it ignores framing and whatever the
camera itself might bump into.

## Limits

20,000 samples, 10,000 obstacles per sample, 1,000,000 different triangles and 50,000,000
visited obstacles and triangles. Above these the check stops with `CAMERA_STAGING_LIMIT`.
Suggestions have a separate budget of the same size and become null when it is spent.
Transparent materials, near clipping, depth of field and the frame edge are not considered.
