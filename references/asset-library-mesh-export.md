# Export one exact asset library mesh

`asset_library_mesh_export.py` exports one static mesh from one exact
`AssetRef`. The library is read through `AssetLibrary` and
`model3d_mesh_import.import_canonical`; output is written through
`model3d_interchange.export_mesh`. The adapter does not change or register
library versions.

## Command line

Run the local command with an existing library directory, an exact reference,
and a destination directory that does not exist:

```sh
python scripts/asset_library_mesh_export.py \
  --library /path/to/library \
  --reference /path/to/ref.json \
  --destination /path/to/new-export \
  --entry model.glb \
  --format glb
```

`ref.json` contains the exact `AssetRef`, for example
`{"id":"example","version":"1.0.0","sha256":"<manifest-sha256>"}`.
`--entry` names a path in the immutable version inventory. Omitting it is
allowed only when the inventory has exactly one supported geometry candidate.
For an object with multiple versions, select the desired exact reference each
time; there is no `latest` lookup. GLB is the default output format. The
destination must be a fresh directory on a filesystem that supports the
repository's exclusive publication operation.

The callable API is `export_library_mesh(library, ref, destination, *,
entry=None, format="glb", limits=None)`. It returns the receipt after
publication. A minimal Python use is:

```python
from asset_library import AssetLibrary
from asset_library_mesh_export import export_library_mesh

library = AssetLibrary("/path/to/library")
receipt = export_library_mesh(
    library,
    {"id": "example", "version": "1.0.0", "sha256": "<manifest-sha256>"},
    "/path/to/new-export",
    entry="model.glb",
)
```

## Scope and checks

The export flattens the selected canonical geometry into a standalone mesh
artifact. The receipt retains the exact source `AssetRef`, selected inventory
entry, and selected source digest; the inventory records digests for all copied
source files. Flattening does not preserve scene hierarchy, animation, skinning,
rig behavior, or arbitrary application metadata. Requests that would silently
lose animation, skins, or required unsupported features fail before publication.
Use a suitable owning exporter when those features must be retained.

Before publishing, the adapter stages the output, reopens the staged GLB or
glTF through the native importer, and compares triangle positions and material
assignments with the selected mesh. Texture dependencies are included in the
inventory and checked through that reopen/import. A failed comparison or
missing dependency leaves no successfully published destination. Publication
uses the shared exclusive directory operation, so an occupied destination is
rejected and never replaced.

The fresh output directory contains `model.<format>` and any exported
texture dependencies, `inventory.json` with byte lengths and SHA-256 digests
for source and output files, and `receipt.json` describing the source reference,
selected entry and source digest, output, and flattened scope. These checks
establish local structural round-trip agreement for the listed properties;
they do not establish Blender behavior or validation by an external tool.

The source library is read-only for this operation. If source bytes no longer
match the immutable inventory, the export fails. Two versions of the same
object remain distinct: use the exact version and manifest digest you intend
to export, and verify the receipt records that reference.
