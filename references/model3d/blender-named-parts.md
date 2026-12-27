# Edit named static Model3D parts in Blender

Issue #49 task 2 uses `scripts/model3d_blender.py` to turn a validated
`rig_models.Geometry` into two editable Blender projects and two GLB exports.
The original part ID selects the object. The offset moves its mesh vertices in
canonical +Y-up, +Z-forward meters. The new base color uses linear RGBA.
If two objects share the target material, the target receives its own copy.

Supply a local Blender 4.5 LTS executable through `HATCH_BLENDER` or the
`executable` argument. The repository's native job pins Blender 4.5.3.
Use a new destination inside a trusted, existing directory on a filesystem
supporting exclusive rename. Under WSL, use the Linux filesystem for the
destination. Blender receives only the generated source GLB and the two
projects it writes under the private working directory.
A missing, non-directory or unwritable parent, a symlink loop in the parent
path or a NUL byte anywhere in the destination path stops with `MODEL3D_EXPORT_PATH`.
A destination that appears before publication stops with
`MODEL3D_EXPORT_EXISTS`, and a filesystem that cannot publish without
replacement stops with `MODEL3D_EXPORT_PUBLISH`. Nothing is published in any
of these cases and the private working directory is removed.

With `scripts` on the Python import path, an existing geometry owner calls:

```python
from model3d_blender import roundtrip_named_part

receipt = roundtrip_named_part(
    geometry, destination,
    part="fin", offset_m=[0.125, 0.25, -0.5],
    base_color=[0.25, 0.125, 0.75, 1], fixture=True,
)
```

Set `fixture` from the geometry's actual provenance. All three GLBs carry the
boolean in `asset.extras.hatchSource.fixture` for the rig reader and AssetLibrary
intake. The Blender objects and reopened GLB nodes also carry it as the
`hatchFixture` custom property. Direct rig import of either Blender project
classifies it as a fixture if any object carries a true marker or the derived
GLB identifies it as a fixture.

| Artifact | How it is produced and checked |
| --- | --- |
| `source.glb` | The existing rig geometry encoder writes all named parts and materials. |
| `source.blend` | Blender imports the generated GLB and saves the first project. |
| `reopened-source.glb` | A fresh Blender process opens the first project and exports the pre-edit state. |
| `edited.blend` | The same process changes the named mesh vertices and shader base color, then saves to a new project. |
| `edited.glb` | A third Blender process opens the edited project and exports its scene. |
| `receipt.json` | The host independently decodes both reopened GLBs and verifies all parts, coordinates, oriented faces, asset and node fixture markers, the reader's fixture classification, and the supported material profile bound to each raw GLB primitive. It records SHA-256 values for the five final artifacts and the effective edit. |

The geometry profile supports at most 64 named triangle parts, 16,384 vertices
and 32,768 triangles in total. It accepts static positions within 10,000 meters,
with distinct float32 positions and no unused vertices per part. Object and mesh
names must fit in 63 UTF-8 bytes and be unique within their Blender namespace.
All material slots must be used. They support opaque, untextured base color,
metallic and roughness factors. The shared-material copy uses the available
name `edited.<part ID>`. Source-authored normals, UVs, textures, morphs, skins,
animation, scene hierarchies, optimization and review have other owners.
The geometry check uses the float32 interchange positions. Both the source and
edited scene must span more than 1e-7 meters on at least one axis. Admission
checks winding against the original coordinate precision and rejects faces
that collapse or reverse during conversion or the translated edit.
The adapter generates area-weighted vertex normals for `source.glb` from
those float32 positions. If the incident face vectors at any vertex cancel
exactly, it omits normals for that part so readers can use flat shading.
Verification checks every oriented triangle and its owning part. It permits
vertex renumbering and normal splits, provided every vertex in each reopened
part belongs to a triangle. Unused vertices can change the imported bounds
even when all faces match. Every part must remain visible in both reopened
exports. Setting `KHR_node_visibility.visible` to `false` on any node stops
publication with `MODEL3D_BLENDER_VERIFY`. Both exports must omit GPU
instancing (`EXT_mesh_gpu_instancing`), animations, skins,
joint and weight attributes, morph targets and mesh or node weights.
The color and scalar material tolerance is 1e-6.
The target's bound RGB must also differ between the two reopened exports,
even when a single color would satisfy both tolerance checks.
Each reopened export must preserve a single material index for all parts
sharing a slot, except for the edited target's private copy in `edited.glb`.
The raw output material check rejects vertex colors, textures, double-sided
rendering, non-opaque alpha modes, emission and shader extensions, even when
the name and numeric factors still match. Explicit default opaque/single-sided/zero
emission values and inert extras are accepted. This verifies the bounded
material profile; it does not establish full renderer or arbitrary material
interoperability.

Run the two-part synthetic fixture and its boundary controls from repository
root, with the rig Python requirements available:

```sh
PYTHONPATH=tests:scripts HATCH_RIG_BLENDER_TEST=1 HATCH_BLENDER=/path/to/blender \
  python -m unittest -v test_model3d_blender
```

The native tests exercise both shared and private materials and both fixture
classifications. The controls reject a missing target, invalid edit vectors,
unsupported attributes, an
unchanged edit, insufficient scene extent, an existing destination and NUL
bytes in publication paths. They exercise missing-runtime cleanup and challenge
the verifier with pre-edit geometry, reversed winding and an incorrect sibling
material. Mutations of both native exports test vertex colors, textures,
sidedness, alpha mode, emission, shader extensions and asset and node fixture
markers. Full #48 integration and #49's provider, multiformat export validation
and interactive review requirements remain open.
