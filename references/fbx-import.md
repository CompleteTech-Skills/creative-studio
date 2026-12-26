# FBX import

`scripts/interop_fbx.py` turns one binary FBX file into a canonical GLB that the rig and
Model3D importers accept. Headless Blender reads the FBX; this repository contains no FBX parser.

```bash
export HATCH_BLENDER=/path/to/blender-4.5/blender
python scripts/interop_fbx.py hero.fbx --destination hero-import
python scripts/hatch.py rig import --model hero-import/model.glb --run-dir hero-rig
```

It needs `requirements-rig.txt`, Blender 4.5 LTS and Linux, where `prlimit` bounds the
Blender process. Other systems get `INTEROP_PLATFORM` instead of an unbounded run. The
program file comes from `--blender`, then `HATCH_BLENDER`, then `PATH`.

The destination must not exist. It appears only after Blender succeeded and
`load_character_model` accepted the GLB, and it holds:

| File | Content |
| --- | --- |
| `source.fbx` | The exact original bytes; the loss report records their SHA-256 |
| `model.glb` | Right-handed, +Y up, meters; skins, blend shapes and one clip per animation stack |
| `loss-report.json` | The `interop-loss-report` |

The command prints a JSON result with the loss report and the measured Blender version, time
and peak memory. Errors are JSON on stderr with exit status 2. From Python, call
`import_fbx(path, destination, limits=None, blender=None)`; it returns the loaded model, the
loss report and the same result.

## Limits and safety

- The source must be a regular `.fbx` file of at most `source_bytes`, binary, version 7.1 or later.
  Links, special files and nonportable names are refused before Blender starts.
- Blender gets a private folder, a copy of the source, a reduced environment, no scripts from the
  file and no online access. It is stopped, with its child processes, when it exceeds
  `timeout_seconds`, `memory_bytes` of resident memory, or the log and output size limits.
- `vertices`, `triangles`, `bones`, `morphs` and `clips` are checked on the parsed file before any
  geometry is built, `duration` before animation is baked, and everything again on the GLB.
- Image paths inside the FBX are never opened. Only embedded media reach the GLB.

These are resource limits, not a security sandbox: Blender still runs as the current user.

## Reading the loss report

Each feature is `preserved`, `approximated` or `unsupported`, with a count and, unless it was
preserved, a reason. Counts come from the parsed FBX, the scene Blender built and the finished GLB,
and the smallest of them decides what counts as kept. Object kinds that the importer does not
read appear as `fbx.<type>.<class>`, so an unfamiliar record is listed rather than skipped.

Always approximated: materials (Phong or Lambert to metallic-roughness), node pivots, polygons with
more than three corners, blend-shape normals and animation curves, which are sampled once per frame.
Always unsupported: cameras, lights, constraints, user properties, linked image files, animation
layers above the base layer, UV sets beyond two and color sets beyond one.

The report covers objects, not every property. Changed custom values inside a material, for
example, are not listed one by one.

## Known refusals

- `INTEROP_FBX_FORMAT` and `INTEROP_FBX_VERSION`: ASCII or pre-7.1 files. Export again as binary FBX.
- `INTEROP_FBX_INBETWEEN`: progressive (in-between) blend shapes, which Blender cannot import.
- `RIG_SHEAR`: the native loader refuses many longer bone chains that pass through Blender, because
  Blender writes bone scales with small rounding noise. The same happens with `.blend` files and is
  tracked in issue #816.
- `RIG_GEOMETRY`: the file has no mesh, such as an animation-only FBX.
