# Camera contract engineering fixtures

These files are original procedural **contract fixtures**, not rendered artwork,
actual camera-animation footage, or production review evidence. `main-camera.json`
uses a 50 mm perspective camera at the identity transform; `optics.json` and
`render.json` define its physical gate and 360×240 raster intent. `registry.json`
pins their exact original bytes. `catalog.json` lists the camera as enabled and active.

`stereo-rig.json`, `panorama.json` and `vr180.json` are records for the
[stereo and 360 panorama contracts](../../references/camera3d-stereo-contracts.md).

```bash
python scripts/camera3d_contracts.py --validate examples/camera3d/main-camera.json
python scripts/camera3d_contracts.py --validate examples/camera3d/registry.json
python scripts/camera3d_contracts.py --validate examples/camera3d/catalog.json
```

The first command validates the camera document and explicitly reports unresolved
references. The registry command additionally validates the actual three files'
SHA-256 values, identities and complete exact-reference closure. The catalog command
checks the camera and the optics that it leads to in the same way. No command
renders an image or implies Blender/browser execution. See
[contract semantics](../../references/camera3d-contracts.md) for the ownership,
coordinate, timing and downstream execution boundaries.
