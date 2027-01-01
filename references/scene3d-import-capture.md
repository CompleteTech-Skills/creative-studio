# Read one imported character

A Scene3D project keeps an imported character or model as an asset record, an
import report, the source hierarchy and a native rig folder. This function reads
one of them from a private copy, so later changes in the project folder can't
reach the reader:

```python
from scene3d_contracts import load_project
from scene3d_import_capture import resolve_captured_import

bundle = load_project(root)
reference = node['asset']  # the exact reference that a scene node carries
with resolve_captured_import(bundle, reference, root, limits={'vertices': 100000}) as captured:
    captured.rig          # the loaded native rig
    captured.imported     # asset, hierarchy and report, as evaluators expect them
    captured.native_root  # the private rig folder
```

Finish all work inside the `with` block: the copy is removed at its end. Nothing
in the project is changed. `limits` is optional and only lowers the budgets of the
rig loader.

## What is copied

Only the files of this import: its asset record, `import-report.json`,
`hierarchy.json` and everything registered under `native/`. Other project files
are not read, so their size or state doesn't matter. The normalized GLB, preview
and validation reports stay behind too. Read a pose or scene with
`capture_verified_files`, see [private input capture](scene3d-capture.md).

## What is checked

Each file must have the SHA-256 that both the project inventory and the asset
record name. The records must also agree with each other:

- The asset, the report and the rig name the same original file.
- All three agree about the test fixture mark, so it can't be dropped or added in
  only one of them.
- The report and hierarchy lie beside the native rig and describe the same source
  files. Matrices are finite numbers.
- Skeleton and animation pins name the loaded rig and its clips. Clip names in the
  report lead to clips that exist.
- Components name meshes and source nodes that exist.

A mismatch raises `RigError`: `SCENE3D_SOURCE_CHANGED` when bytes or pins differ
from the project, `SCENE3D_CONTRACT` when records are malformed or disagree, and
`SCENE3D_IMPORT_INVALID` when the rig files can't be read. The rig loader keeps its
own codes. If someone changes every record and hash together, nothing here can
notice it.

## Limits

- `captured.imported` has no library reference and no authoring nodes, because a
  project doesn't keep them. Don't pass it to `add_import`; use `resolve_import`
  with the asset library for that.
- It chooses no shot, time, clip or pose, and approves nothing.
- A record that the importer didn't make, such as a generated mesh, is refused.
