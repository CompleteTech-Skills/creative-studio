# Camera catalog and shot overrides

`scripts/camera3d_catalog.py` keeps track of camera versions and applies the changes
that one shot makes to a camera. It renders nothing.

## The catalog record

A `camera3d-catalog` holds four things besides its ID and version:

| Field | Holds |
| --- | --- |
| `cameras` | References to camera documents, at most 4096. The list may be empty |
| `enabled` | The cameras that shots may use, as exact copies of entries in `cameras` |
| `active` | One entry of `enabled`, or null when no camera is chosen |
| `metadata` | Name, description and provenance of the catalog |

- **Identity:** a camera version is its ID and version together. Neither that pair nor a
  path may occur twice. Paths that differ only in letter case or Unicode form count as
  the same path.
- **Several versions of one camera** can be listed, and enabled, side by side.
- **Names are labels.** The name of a camera is in its own document, may change between
  versions and may repeat. Only the ID and version identify it.
- **No sizes or axes:** the catalog has none of its own. Camera positions are in meters,
  lens and sensor sizes in millimeters, and a camera looks along its local -Z, as
  [the contract guide](camera3d-contracts.md) says.
- **Growth:** version 1 of this record may accept more later, but it never refuses what
  it accepts now.

## Check a catalog and its files

```bash
python scripts/camera3d_contracts.py --validate examples/camera3d/catalog.json
```

Paths are relative to the folder of the catalog. In Python,
`load_catalog(root, catalog)` takes the folder as `root` and also returns the documents.
Both follow every file that the catalog names, also through its cameras, their optics,
constraints, targets and animations, and compare each with its SHA-256. A missing or
changed file, a symbolic link or a path outside the folder is an error that names the
file.

- `files_checked` counts every file except the catalog itself.
- `files_hashed_only` counts the ones among them that were **not opened**: scenes,
  animation projects and other files that belong to another part of the repository. Their
  bytes are the expected ones, but whether their content is valid is not checked.
- One file can have at most 8 MiB, all files together 256 MiB, and one catalog can lead
  to at most 4096 files. A longer catalog is still a valid record.

`validate(catalog)` checks the record alone and opens no file.

## Change a catalog

`update_catalog` returns the next version and leaves the given one as it is. The version
must increase, compared number by number: 1.10.0 is above 1.9.0.

- `add` puts a camera into the catalog. It is not enabled by that.
- `enabled` and `active` replace those fields. To disable the active camera, choose
  another one or pass `active=None` in the same call. Nothing is chosen for you.
- `remove` takes a camera out of all three fields. It needs `referenced`, a list of the
  references that the shots and rigs of the project use, and fails if the camera version
  is among them, whatever its path or hash. Leave the catalog's own references out of
  that list. The function can't see the project, so an empty list is taken at its word.

No camera file is changed or deleted by this.

## Change a camera

`revise_camera` returns a newer version of a camera document, or a copy under `new_id`.
It can replace the name, the whole local transform and the optics reference. Parent,
constraints, animation and provenance stay, so update the provenance yourself if the
change calls for it. A catalog refers to the file, so export the new version and add a
reference with its hash.

`resolve_camera` returns the camera and optics of one shot after its overrides, which
have the form of `overrides` in a `camera3d-binding`. Two limits:

- It matches documents to references by ID and version only. A reference holds the hash
  of a file, so load the documents with `load_catalog` or `load_registry`, which check it.
- Its camera keeps the ID and version of the original although the content can differ. Use
  it for that shot, and don't export it: `revise_camera` makes a version of its own.

`evaluation_sha256` identifies the resolved values as they are written: 24 and 24.0 give
different hashes.

`export_document` writes any valid Camera3D document to a new file in an existing folder
and returns the SHA-256 for a reference to it. The complete file appears at once, and
nothing that already has the name is replaced. Links in the path of the folder are
followed.
