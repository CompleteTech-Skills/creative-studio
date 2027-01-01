# Inspect a registered prefab before scene use

`asset_library_prefab` provides an offline admission check for one exact prefab
version in an existing `AssetLibrary`. It reads the selected root manifest and
its native Scene3D dependencies as verified original bytes, registers those
bytes with `scene3d_prefabs.PrefabLibrary`, and exercises a real instance and
expansion. It does not change the library, its annotations, or review state.

Use `inspect_registered_prefab(library, asset_ref, root_manifest_path, scene,
instance_id, ...)` from `scripts/asset_library_prefab.py`. Optional `parent`,
`transform`, and `overrides` arguments configure the tested instance. `limits`
can lower the node, file, and total byte budgets.

## Inputs and source closure

The caller supplies an `AssetRef` (`id`, semantic `version`, and manifest
`sha256`) and the explicit logical path of that version's root manifest. The
adapter does not choose a latest version or guess a manifest from a directory.
The AssetLibrary must contain the exact version and path. Its manifest and
payload hashes are verified through `AssetLibrary`; each native reference is
then checked against the exact path, identity, version, and digest within the
selected version before its bytes are passed to `PrefabLibrary.register_bytes`.

The initial supported root is a Scene3D prefab manifest. Its closed native
dependency set may contain Scene3D prefab and Scene3D animation JSON only.
References must resolve inside the selected registered AssetLibrary version;
missing references, conflicting exact identities, changed bytes, cycles, and
unsupported kinds or formats fail with an explicit diagnostic. This check does
not import network or filesystem resources into the library. External assets
and unresolved resources are rejected.

The root and every dependency are subject to the existing AssetLibrary and
Scene3D manifest size, file-count, depth, and expansion budgets. An explicit
root path is always required, including when a version stores more than one
JSON file. Input data is never rewritten to make it validate.

## Instantiation and result

After dependency admission, the adapter instantiates the exact prefab with
`PrefabLibrary.instantiate`, then expands it using `PrefabLibrary.expand`.
Callers may provide an instance transform and overrides; the normal Scene3D
validation rules apply, including valid transform values and prefab parameter,
material, and node override constraints. The expanded graph is evaluated with
the Scene3D graph service to report the resulting node world placement. Any
failure leaves the registered AssetLibrary and its review annotations intact.

The result identifies the root AssetRef and manifest path, records dependency
hashes, preserves whether the source closure is fixture data, reports the
expanded node and animation counts, and includes the instantiated root's world
matrix. The counts describe the exercised expansion, including derived
animation documents returned by the prefab service. They are technical
inspection evidence; they do not claim renderer compatibility, visual
acceptance, or production approval.

## Scope boundaries

This adapter checks registration and Scene3D prefab instantiation for the
provided exact closure. It does not perform environment verification, enumerate
generic package contents, validate GLB/glTF, test a renderer, or modify library
publication or review records. Blender, FreeCAD, and OpenSCAD are not required
for this offline JSON check.
