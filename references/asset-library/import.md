# Native GLB, glTF and static OBJ import

`ImportPipeline` in `scripts/asset_library_import.py` imports one local glTF 2.0
asset in GLB or glTF form, or a geometry-only OBJ, into an existing canonical `AssetLibrary`. Pass an `AssetIdentity`,
a semantic version, `AssetMetadata`, and a file with license evidence.
`probe(source)` inventories exact source files and embedded data and estimates
native geometry load without producing a library version.

```python
from asset_library import AssetLibrary
from asset_library_import import ImportPipeline, resolve_import

library = AssetLibrary("/path/to/library")
reference = ImportPipeline(library).import_asset(
    "/path/to/asset.gltf",
    identity=identity,
    version="1.0.0",
    metadata=metadata,
    license_file="/path/to/license.txt",
    unit_scale=1.0,
)
report = resolve_import(AssetLibrary("/path/to/library"), reference)
```

The importer captures a private copy of the source and its local buffers and
images. Resource paths must fit the existing Scene3D portable path profile.
The source format is determined by its glTF content and must match the
`.glb` or `.gltf` extension. The original filename, resource paths, roles,
size and hashes are retained. A probed embedded buffer is hashed at its
declared byte length. Exact original file bytes are available under
`source/`, including any original buffer padding. License evidence is available
as `license.txt`. Preserve the exact version reference returned by the import
to retrieve those bytes after reopening.

Khronos validates the captured original and the resulting self-contained GLB.
The importer combines buffers and embeds URI-backed PNG or JPEG images, then
reopens the result using the native geometry and rig reader. It keeps source
node indices, materials, skins, morph targets and animation declarations.
A non-default source unit scale in the range `[0.001, 1000000]` applies an
explicit uniform transform above the source scene roots and scales reserved
native world-space bone tails. Camera clipping planes, orthographic camera
magnitudes and punctual light ranges retain their declared values. The source and
output convention is glTF right-handed Y-up. The retained conversion and
`import-report.json` record the requested scale and checked hashes.
A source's `extras` can hold any JSON value within the JSON limits. A wrong
value inside a Hatch record, such as a number as `hatchMeshId`, can still stop
the import. Fixture marking replaces a non-object value at either
`asset.extras` or `asset.extras.hatchSource` in `normalized.glb`. The retained
source preserves the original bytes.
`diagnostic.png` shows the imported base mesh vertices before applying morph weights or skinning
and ships as technical evidence. Reviewed preview production remains in #145.

This profile accepts native triangle geometry and the recognized glTF material
and texture transform extensions. Optional punctual light declarations can
be retained in the GLB. The native reader's declared extension, geometry,
rig and texture restrictions still apply. Unknown extensions require a
separate adapter. Input limits are the tighter of the library, snapshot
and caller limits. The native preflight estimates aggregate geometry
work before decoding. The importer checks the projected packed GLB size and
reserves combined geometry and preview memory before assigning the remaining
budget to the native texture reader. General Blender ingestion, arbitrary
basis changes, batch import, and general asset generation remain open in #139.

An optional `cancelled` callable is polled during probing, staging and under
the registry writer lock immediately before publication. A true result raises
`LIBRARY_IMPORT_CANCELLED`; a failing or unreadable callback result raises
`ASSET_IMPORT_CANCEL_CHECK`, while a `RigError` raised by the callback is
returned unchanged. Cancellation before publication rolls back pending writes.
SQLite may wait for its existing busy timeout, and synchronous validator calls
are checked between invocations. On Linux, cancellation also stops and reaps
the Blender worker process group. If the importer itself is killed, the worker
can continue until it finishes or reaches its CPU limit.

Run the focused tests with the optional rig Python dependencies, Node.js,
and the pinned offline `gltf-validator` package from `tools/rig/package-lock.json`.

```sh
HATCH_GLTF_VALIDATOR_ROOT=/path/to/node_modules/gltf-validator \
  PYTHONPATH=scripts:tests python -m unittest test_rig_asset_library_import -v
```

## Batch inventory probe

`probe_batch(sources)` inventories an explicit sequence of local source paths without
creating library versions. It preserves caller order and probes each selection
serially with the same checks and report fields as `probe`. Repeated paths are
kept as separate selections. It does not crawl directories, convert assets, or
render previews.

The hard limits are 32 selections and 512 MiB of cumulative inventory bytes.
`max_items` and `max_inventory_bytes` can request lower ceilings. The selection
count is validated before any source is opened. The byte budget counts every file
in a successful probe's `files` inventory, including local buffers and images.
Probing stops when the budget is exhausted; no later source is opened. Cancellation
also stops the batch. Each result records its original zero-based input index and
either the ordinary probe report or a sanitized failure, so a malformed or missing
source does not obscure its valid neighbors. The response has `stopped` set to
`cancelled`, `budget_exhausted`, or `None`, the applicable `stop_index` (or `None`),
and the total `inventory_bytes`. A source's `geometry_validated` value is exactly
the value returned by `probe` for that source.

```python
paths = ["/assets/hero.glb", "/assets/prop.gltf", "/assets/hero.glb"]
batch = ImportPipeline(library).probe_batch(paths, max_items=8,
                                              max_inventory_bytes=64 * 1024**2)
for item in batch["results"]:
    if "error" in item:
        print(item["index"], item["error"]["code"])
    else:
        print(item["index"], item["probe"]["format"],
              item["probe"]["geometry_validated"])
print(batch["stopped"], batch["stop_index"], batch["inventory_bytes"])
```

The example deliberately repeats a selection: each entry remains independently
associated with its input index. Batch probing is inventory only; it never calls
`import_asset` or publishes a library version.

## Static Wavefront OBJ

Pass a local `.obj` source to `import_asset` with the same metadata and license
inputs. This profile accepts UTF-8 polygonal meshes with XYZ positions, optional
two-component texture coordinates, and optional explicit normals. It accepts
object and group names, and smoothing can be disabled with `s off` or `s 0`.
The OBJ reader triangulates planar simple polygons with tolerances relative to
each face's extent, splits vertices at attribute seams, and maps bottom-left
OBJ UVs to top-left glTF UVs. Supply complete UV and normal corner references
within each mesh that uses them.
Supply coordinates in right-handed Y-up and set `unit_scale` for conversion to
meters.

The profile rejects `mtllib` and `usemtl` declarations with `RIG_OBJ_MATERIAL`
before reading any material file. The GLB uses glTF's implicit default
material, so technical validation records zero authored materials. Other
unsupported directives or coordinate widths also fail the import. The OBJ
parser checks the caller's time budget between source records and after
triangulating each face. `probe` checks the
captured geometry and inventories the single source. The preflight records
the captured OBJ size alongside the generated glTF JSON and binary sizes.
The parser reads OBJ position coordinates as binary64. Probe and import check
the triangles in that numeric representation against the float32 positions
the GLB will encode. They report `RIG_OBJ_PRECISION` if the conversion collapses
a triangle, turns its normal by 90 degrees or more, or gives a collinear
triangle area. The original decimal coordinates remain in the retained OBJ.
The version retains the original bytes under
`source/model.obj` and records the original filename and SHA-256.
The normalized GLB keeps faces from separate object declarations distinct,
even when object labels or group names repeat. Mesh extras preserve the
authored object label, declaration order, and group names. Generic library
registration retains the historical header rules for existing sealed sources.
Khronos validates the normalized GLB, with its receipt retained as
`normalized-khronos.json`. The OBJ source has native geometry checks.

## Packed Blender triangle fixture

On Linux with `/usr/bin/prlimit` and `wait4`, set `HATCH_BLENDER` to Blender 4.5.3
build `67807e1800cc` and use the same library and license metadata.

```python
reference = ImportPipeline(library).import_blender_fixture(
    identity=identity,
    version="1.0.0",
    metadata=metadata,
    license_file="/path/to/license.txt",
)
```

The fixed worker builds a static, untextured triangle in a private workspace,
packs its dependency closure, and writes the scene to a Blender library file.
The library stores scene data without the workspace file-browser state. A
separate Blender process reopens the exact original with auto-execution
disabled. Both calls share the configured Blender process deadline. Linux
enforces the virtual address space limit, set to eight times the configured
resident budget to allow Blender's memory mappings. Each child's
kernel-reported peak RSS must fit the resident budget before the adapter
admits its output. The fixture API takes no source path, and
`import_asset` rejects `.blend` paths before launching Blender.

The canonical version retains exact Blender bytes at `source/fixture.blend`,
the direct export at `source/model.glb`, and the normalized runtime payload at
`normalized.glb`. Both GLBs pass the pinned Khronos Validator 2.0.0-dev.3.10.
The native reader checks the triangle's coordinates and winding in right-handed
Y-up meters. `import-report.json` retains both process observations, the
Blender build and worker hash, and the source and derivative digests.
To replay the recorded argument arrays, use a fresh private working directory
for `<workspace>`, the configured Blender executable for `<blender>`, and the
packaged `scripts/asset_import_worker.py` for `<worker>`. Run `create` before
`reopen` in the same directory within the reported shared deadline.
The fixture covers one mesh without external resources, materials, rigs, or animation.

Run the focused suite with `HATCH_BLENDER` and the validator path set to
exercise the Blender roundtrip.
