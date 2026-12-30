# Evaluated Scene3D camera to glTF

`camera3d_gltf.export_camera` writes one evaluated Scene3D camera as a
self-contained glTF JSON scene. It samples an already evaluated state; it does
not evaluate animation, render an image, or export a scene's geometry.

```python
from scene3d_evaluate import evaluate_scene
from camera3d_gltf import export_camera

evaluation = evaluate_scene(project, "scene-id", "shot-id", 7)
result = export_camera(evaluation, {"width": 960, "height": 540}, "output/frame-7-camera")
```

The destination must be new. The output contains `camera.gltf` and a JSON
sidecar named `camera.json`. The glTF has one scene and camera node, with the
evaluated world transform and glTF camera parameters. Perspective exports keep
the vertical field of view, raster aspect ratio and clipping planes;
orthographic exports keep the evaluated vertical half extent, raster aspect
ratio and clipping planes. The glTF matrix is serialized in column-major order.
The sidecar identifies the sampled frame and time, source scene and shot,
camera ID, source state and its SHA-256, the glTF filename and its SHA-256, and
the export losses. The orthographic `xmag` and `ymag` values are horizontal and
vertical half extents; the horizontal extent follows the raster aspect ratio.

Scene3D uses the shared `scene3d_evaluate.camera_matrices` conversion so the
export shares its camera math and transform checks. A nonrigid or reflected
world transform, unsupported projection, invalid raster, or occupied
destination is rejected. The format cannot carry authored targeting or
constraints, camera animation, depth of field, or unsupported optics; those
losses are reported in the sidecar rather than silently inferred. The exported
camera is a single frame, not an animation or transition sample.

The JSON and sidecar are engineering interchange artifacts. Their validity
does not establish that an external application rendered the same image,
independent consumer acceptance, or artistic review.
