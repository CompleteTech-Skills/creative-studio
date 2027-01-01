# Director shot camera revisions

`director_camera_revision.revise_camera` creates a portable Scene3D project revision
that changes the camera framing for one existing shot. It uses the Scene3D owner
for project admission and the Director publisher for fresh, exclusive destination
publication. It does not render frames, resume workers, or plan general project
revisions.

## API

```python
from director_camera_revision import revise_camera

report = revise_camera(
    source="project-folder",
    destination="project-framing-v2",
    shot_id="closeup",
    expected_project_sha256="<sha256 of the admitted project.json bytes>",
    transform={
        "translation": [0.0, 1.2, 4.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
    },
)
```

The expected digest is the SHA-256 of the actual root `project.json` bytes, not
its parsed or canonical JSON. Admission checks the complete hash-bound project
closure, then checks this digest and resolves exactly one shot by its exact
immutable identity. A changed project or a stale digest is rejected before
publication. Transform values follow the Scene3D typed transform contract:
translation and scale are three finite numbers, rotation is a unit XYZW
quaternion, and optional pivot is a three-number vector. The transform replaces
the selected shot's `camera_overrides.transform`; it does not edit the camera
node or any other shot's overrides.

The returned report identifies the shot and its affected half-open frame interval
`[0, duration_frames)`. Existing shot animation, scene and other shot documents
remain in the project closure. The selected shot manifest and project references
are revised to point to the new immutable manifest bytes; inventories and hashes
are recomputed for publication. Existing review receipts and provenance remain
historical evidence for their original inputs. A modified shot is not marked
approved and receives no copied approval.

The destination must be new. Publication validates the complete staged Scene3D
project before the existing exclusive directory publisher promotes it. Occupied
destinations, invalid transforms, changed input bytes and stale expected digests
fail without replacing the source or destination. Reopen the published folder
with `scene3d_contracts.load_project` before using it. The original source folder
remains available as the rollback version.

## Command line

Write the typed transform as JSON, then pass the source directory, a fresh
output directory, the shot ID and the root project byte digest:

```bash
python scripts/director_camera_revision.py \
  --source INPUT_PROJECT \
  --destination NEW_PROJECT \
  --shot closeup \
  --expected-project-sha256 PROJECT_JSON_SHA256 \
  --transform camera-transform.json
```

`camera-transform.json` contains the same transform object shown in the API
example. The command prints the publication report as JSON, including the
selected shot, affected frame range and new project and shot references.

## Evaluation and limits

`scene3d_evaluate.evaluate_scene` applies the shot's camera override during frame
evaluation, and `camera_matrices` maps that evaluated camera to the canonical
Camera3D projection owner. These checks establish contract-valid state and camera
matrices at requested frames. They do not show rendered pixels, visual quality,
worker behavior, or human approval. A caller or reviewer must make those
separate decisions. Native rendering and general revision planning are outside
this operation.
