# Read-only verification of registered Scene3D environments

`asset_library_environment.validate_environment(library, reference, limits=None)`
verifies one exact AssetLibrary `AssetRef`. It accepts only the supported
`environment` category and a self-contained generated Scene3D project. It does
not resolve a latest version or substitute another library entry.

## Supported layout

The version manifest must identify the environment and declare the portable
project inventory as its own file records. The inventory contains a root
`project.json` plus the generated Scene3D manifests and geometry files that
project references. Paths are relative portable names; references in the
project must resolve within this inventory. The library manifest's file
records are authoritative for each path, byte count, and SHA-256. External
files, unresolved references, unsupported project records, and extra closure
outside the declared inventory are rejected.

The verifier first inspects the exact library version and obtains the verified
bytes through AssetLibrary. It stages only the bounded project inventory in a
private temporary directory, preserving each relative path. Scene3D's
`load_project` resolves and validates the project closure, and
`scene3d_environment.load_meshes` decodes its generated mesh files. A matching
category label or a successful manifest parse alone is not evidence of usable
geometry.

## Technical result

The report describes the verified source inventory with its paths, byte counts,
and SHA-256 digests. It counts actual generated mesh nodes and decoded geometry,
and reports bounds after applying the Scene3D node transforms. The verifier
fails closed for a missing mesh, empty geometry, invalid or unresolved content
references, unsupported generated content, or an inventory over the configured
byte budget. Limits can be tightened by the caller; they do not expand the
supported format.

This is technical verification only. It does not render the project or establish
artistic quality, renderer compatibility, production readiness, or approval.
Visual review remains `unreviewed` and production approval remains false until
an authorized reviewer records those decisions through the appropriate review
process.

## Evidence

`tests/test_rig_asset_library_environment.py` builds a real generated room,
registers it in a temporary AssetLibrary, and compares reported dimensions with
independently calculated expectations. It also exercises a missing mesh, a bad
content reference, an unrelated category, and an inventory over the byte budget.
These checks establish local technical behavior; they are not visual review or
production approval.
