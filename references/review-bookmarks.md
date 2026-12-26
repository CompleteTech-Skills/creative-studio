# Review bookmarks and annotations

Two strict, versioned records let reviewers share what they saw in the offline rig viewer.
`review-bookmarks` holds named camera views. `review-annotations` holds notes pinned to
surface points. The viewer saves and loads bookmarks. It does not show or place annotations
yet; that record is only defined and validated here.

```python
from review_bookmarks import read_contract

bookmarks = read_contract('review-bookmarks.json')
```

Validation needs `requirements-rig.txt`. Failures raise `RigError` with a `REVIEW_*` or
`RIG_*` code. Definitions live in `scripts/review_bookmarks.py`, and `python
scripts/generate_schemas.py` writes the matching `profiles/review-*.schema.json` files.

Points are in the canonical space of the exported GLB: `+Y` up, `+Z` forward, meters.

## `review-bookmarks`

```json
{
  "schema_version": 1,
  "kind": "review-bookmarks",
  "id": "review-bookmarks",
  "version": "1.0.0",
  "subject": {
    "id": "milo",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  },
  "bookmarks": [
    {
      "label": "Left shoulder, front",
      "position": [-0.6, 1.5, 2.25],
      "target": [-0.2, 1.4, 0],
      "up": [0, 1, 0],
      "fov_deg": 26.99,
      "projection": "perspective",
      "active_mode": "weights"
    }
  ]
}
```

- `subject` is what was open when the list was last changed: the rig's `id`, and the
  `rig_sha256` from the viewer's `review.json`. It is null when unknown. The viewer still
  loads a list saved for another revision, so that two revisions can be compared from the
  same views, and says that it was saved elsewhere.
- `bookmarks` is in display order. Labels are unique and at most 128 characters.
- `position`, `target` and `up` place the camera. `up` is a unit vector. The camera must be
  away from its target and must not look along `up`.
- `fov_deg` is the vertical field of view, from 1 to 170 degrees.
- `projection` is `perspective` or `orthographic`. An orthographic view shows a height of
  `2 * distance * tan(fov_deg / 2)`, where `distance` runs from `position` to `target`. Both
  projections therefore show the target at the same size.
- `active_mode` is `shaded`, `wireframe`, `weights` or `weights-wireframe`.

A bookmark does not record the clip, the time, the pose or the bone selected for `weights`.
The height of the picture is fixed and its width follows the viewer's window, so compare
screenshots taken at one window size.

### In the viewer

The Camera panel saves the current view, flies back to a saved one, reorders and deletes
views, and saves or loads `review-bookmarks.json`. Loading replaces the list. A file that
breaks the format is refused and leaves the list as it was. With reduced motion, either the
viewer's own setting or the system's, the camera jumps instead of flying.

The viewer checks the same schema, embedded in `review.json`, and the same camera rules. Two
checks are left to `read_contract`: repeated JSON keys and `extensions` paths that collide.

The lens stays fixed while you orbit, pan or zoom. `35mm`, `50mm` and `85mm` are full-frame
lenses with a 24 mm sensor height, about 37.8, 27.0 and 16.1 degrees. Changing the lens
moves the camera so that the target keeps its size, which leaves only the perspective
different. `Orthographic` keeps the field of view and changes the projection.

Scripts can use `window.hatchReview.bookmarks`: `save(label)`, `go(label, {seconds: 0})`,
`move(label, step)`, `remove(label)`, `load(document)` and `document`. The current view is
`window.hatchReview.camera.view`.

## `review-annotations`

```json
{
  "schema_version": 1,
  "kind": "review-annotations",
  "id": "review-annotations",
  "version": "1.0.0",
  "subject": null,
  "annotations": [
    {
      "pin_id": "pin-1",
      "world_pos": [-0.2, 1.4, 0.08],
      "surface_normal": [0, 0, 1],
      "severity": "warning",
      "note": "The sleeve cuts into the arm here.",
      "resolved": false
    }
  ]
}
```

- `pin_id` is unique within the record.
- `world_pos` is the point as displayed, after node transforms and skinning. On an animated
  rig it fits one moment only, so name the clip and time in the note.
- `surface_normal` is a unit vector, or null when it was not measured.
- `severity` is `info`, `warning` or `error`.
- `note` is plain text of up to 4096 characters and may contain line breaks. Anything that
  shows a label or a note must insert it as text, never as HTML.

Both records may carry `extensions`, a list of namespaced payload files as in the Model3D
records. Validation checks their paths and does not open them. The viewer keeps them when it
saves a list that it loaded.
