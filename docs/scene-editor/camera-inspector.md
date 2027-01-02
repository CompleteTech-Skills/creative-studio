# Camera inspector

`editor3d_camera_inspector` provides an offline inspection and preview helper
for an editor binding to native Camera3D camera, optics and render documents.
The Camera3D documents remain authoritative: the editor binding identifies the
camera asset, while the inspector validates its referenced optics and render
settings before exposing edits.

## Inspect and preview

The inspector reports controls supported by the active projection. Perspective
cameras expose focal length, sensor dimensions and fit, gate shift, clipping
planes and depth of field. Orthographic cameras expose orthographic height,
gate shift and clipping planes. Controls that do not apply to the active
projection carry an explicit unavailable reason; an orthographic camera has no
optical field of view. Viewport navigation is independent of these authored
camera values.

Supply world-space landmarks and the evaluated camera world transform to get
top-left-origin raster coordinates, normalized device coordinates, camera-space
depth and an inside/clipped result for each landmark. Parent transforms must be
resolved and composed before preview; the helper consumes the evaluated camera
transform and does not infer scene animation or missing parents. The projection
uses the shared `camera3d_math` reference model, including render dimensions,
pixel aspect, gate fit, overscan and optical shift.

```python
from editor3d_camera_inspector import inspect_camera

result = inspect_camera(
    resource_root,
    camera_document,
    render_document,
    {"subject": [0.0, 1.0, -4.0]},
    parent_world=evaluated_parent_world,
)
print(result["controls"])
print(result["landmarks"]["subject"])
```

The root is a directory path that supplies the bounded resource context used
to resolve and verify referenced optics. The camera and render arguments are
native Camera3D documents. Landmark points are in canonical world coordinates
(meters, right-handed Y-up). If the camera declares a scene parent, pass its
already evaluated rigid world matrix as `parent_world`; the helper composes it
with the camera's local transform. Raster positions are pixel-edge coordinates
with the origin at the upper left.

## Edit optics

An optics edit returns a new validated `camera3d-optics` document with a new
identity. It leaves the supplied source documents unchanged. Persist or bind the
returned document only through the owning application workflow; this helper
does not save files or create project revisions.

```python
result = inspect_camera(
    resource_root,
    camera_document,
    render_document,
    {"subject": [0.0, 1.0, -4.0]},
    optics_edit={
        "id": "camera-optics-closeup",
        "version": "1.0.0",
        "projection": {"focal_length_mm": 50.0},
    },
)
edited_optics = result["optics"]
```

Edits are projection-specific and native validation enforces positive focal
length or orthographic height and valid clipping planes. A stale referenced
dependency is rejected instead of silently previewing old optical data. The
inspector reports authored depth-of-field values as a control, while marking
depth-of-field preview unavailable because point projection has no blur model.

## Scope

This helper computes a mathematical landmark preview; it does not render an
image or establish Blender, browser or artistic parity. Path animation,
browser controls, scene editing, project persistence and project commits are
outside its scope. The caller supplies already evaluated parent/camera state.
