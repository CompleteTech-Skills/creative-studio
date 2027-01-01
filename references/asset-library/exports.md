# GLB and glTF export

`ExportPipeline` in `scripts/asset_library_export.py` writes one exact asset
version from an `AssetLibrary` to a new folder that other programs can open.

```python
from asset_library import AssetLibrary
from asset_library_export import ExportPipeline

pipeline = ExportPipeline(AssetLibrary("/path/to/library"))
receipt = pipeline.export(reference, "/path/to/new-folder", format="gltf",
                          required_capabilities=["skins", "animation"])
```

| File | Content |
| --- | --- |
| `asset.glb`, or `asset.gltf` with `asset.bin` | The model. Images are inside `asset.glb` or `asset.bin`. |
| `licenses/<id>-<version>/` | The license evidence of this version and of every version it names as dependency, parent or style reference. |
| `export.json` | The receipt: the source version, author, license, provenance, checks, and the size and hash of every other file. |

Keep the folder together when you pass the model on. An export grants no
rights: the receipt repeats the library's record, including the source address
entered at import, and `production_approved` is always `false`. Permission
files are listed by name and hash only, because they can be private letters.

## What is checked before the folder appears

1. The stored bytes of the version, and of every version it names, match their
   hashes. The limit is 256 versions.
2. The exported file holds the same glTF document and buffer bytes as the
   library's `normalized.glb`: geometry, hierarchy, names, materials, images,
   skins, morph targets, animation and extras. A GLB export is a byte-for-byte copy.
3. `ImportPipeline` imports the exported files into a throwaway library. That
   includes the Khronos validator and decoding the model.
4. The files on disk are still the ones that were checked.

The comparison is with the library's `normalized.glb`, not with the file that
was imported first. How the model looks isn't checked.

Import has already applied the unit scale to `normalized.glb`. The receipt's
`compatibility.unit_scale` only records it, so import an export with
`unit_scale=1.0`. Its `normalized.glb` is then identical to the first one.

## Limits and failures

- An asset that import would refuse can't be exported. With the default limits that
  includes models over roughly 15 MB.
  `limits` can only lower the limits. `read_own_file` still returns the
  stored bytes.
- The model and its license files can hold 256 MiB together.
- `runtime_path` selects another GLB of the version, such as the
  `normalized.glb` of a Scene3D import. It must not need other files.
- `required_capabilities` refuses a model that lacks one of `geometry`,
  `materials`, `textures`, `skins`, `animation` or `morphs`.
- The parent folder must exist, outside the library. It may be reached through
  a link. An existing destination is never changed, also when two exports
  choose the same name at once.
- The folder appears in one step and complete, or not at all. A process that is
  killed can leave a hidden `.asset-export-*` folder beside the destination,
  which can be deleted. The new folder is readable by its owner only.
- Failures are `RigError` reports with a code and no local path.
- `export_batch` runs one to eight requests in order. When one fails, the
  earlier exports stay, and `preserved` in the report says how many there are.

Blender files and other formats are not supported.

To export both formats from the command line, save the reference that the import
returned as a JSON file:

```sh
python scripts/demonstrate_asset_export.py --library /path/to/library \
  --reference-file reference.json --destination NEW_FOLDER
```

The requirements and the validator setup are those of [import](import.md). Tests:

```sh
HATCH_GLTF_VALIDATOR_ROOT=/path/to/node_modules/gltf-validator \
  PYTHONPATH=scripts:tests python -m unittest test_rig_asset_export -v
```
