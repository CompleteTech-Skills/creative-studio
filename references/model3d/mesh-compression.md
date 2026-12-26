# Model3D mesh compression

`scripts/model3d_compress.py` shrinks a finished GLB for delivery with
[glTF Transform](https://gltf-transform.dev/), then checks the result against the
source before it publishes anything. It changes neither the source nor the default
uncompressed exports.

```sh
python scripts/model3d_compress.py capabilities
python scripts/model3d_compress.py compress --file model.glb --destination compressed --profile meshopt
```

It needs `requirements-rig.txt`, Node, the packages in `tools/rig` for the Khronos
validator, and `@gltf-transform/cli`, which this repository does not install. Name the
CLI file with `--gltf-transform` or `HATCH_GLTF_TRANSFORM`; otherwise `gltf-transform` is
looked up on `PATH`. A `.js`, `.cjs` or `.mjs` file is started with Node. Without the
tool, the command stops with `MODEL3D_COMPRESS_TOOL_MISSING`.

| Profile | Extensions the viewer must support |
| --- | --- |
| `quantize` (default) | `KHR_mesh_quantization` |
| `meshopt` | `EXT_meshopt_compression`, `KHR_mesh_quantization` |
| `draco` | `KHR_draco_mesh_compression` |

## What is checked

The destination is a new directory with `model.glb` and `manifest.json`. It appears only
when every check passes:

- The file is smaller than the source and requires exactly the profile's extensions.
- The Khronos validator reports no errors. It does not decode Draco or meshopt data, so
  those files are decoded again with glTF Transform for the next two checks.
- Every triangle matches a source triangle with the same winding, and each primitive keeps
  its attributes, material name and texture images. Vertices may be merged or reordered.
- No vertex moves further than `--tolerance-m`, 0.001 m by default. The distance is
  measured to the nearest compressed vertex, in world space, for every placement.

Details finer than one step of the position grid can collapse. The manifest counts such
triangles in `collapsed_triangles`. `--position-bits` (8 to 16, default 14) makes the grid
finer. The grid spans the mesh's longest side, so a 10 m mesh at 14 bits already moves
vertices by up to about 0.7 mm.

Errors of normals, texture coordinates and colors are not measured.

## Accepted sources

One GLB with embedded buffers and images, one scene, and every mesh placed in it. Skins,
animations, morph targets, already compressed files and extensions other than the
supported material ones are refused, because their error could not be measured. Mesh
simplification and texture compression are separate work.

`manifest.json` follows `profiles/model3d-compression.schema.json`. It records both files'
sizes and SHA-256, the tool version (null if the tool did not report one), the counts, the
tolerance and the measured error.
