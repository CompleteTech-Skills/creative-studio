# Edit the named parts of a model

`scripts/model3d_semantic.py` splits a model into named parts that can be moved, grouped, hidden, labelled, copied, replaced, cut, joined and recolored. Every edit returns a new revision and leaves the one before it unchanged. `scripts/model3d_semantic_io.py` saves and loads revisions. There is no command line yet; use the functions from Python with `scripts` on the module path.

```python
import numpy as np
from model3d_primitives import primitive
from model3d_semantic import create_asset, evaluated_geometry, reparent_part, transform_part
from model3d_semantic_io import load_asset, save_asset
from rig_models import Geometry

body = primitive('box', dict(width=1, height=2, depth=1), name='body').mesh
head = primitive('sphere', dict(radius=.3), name='head').mesh
asset = create_asset(Geometry([body, head], materials=[{}]), asset_id='figure')
asset = reparent_part(asset, 'head', 'body')
up = np.eye(4)
up[1, 3] = 1.3
asset = transform_part(asset, 'head', up)
save_asset(asset, 'output/figure-v3')
geometry = evaluated_geometry(load_asset('output/figure-v3'))
```

`evaluated_geometry` returns the visible model in world space. Pass it to `model3d_interchange.export_mesh` for GLB, glTF or OBJ. These files hold the meshes in their final place, without the tree of parts.

## Parts

`create_asset` makes one part of every mesh and names it after the mesh. Names have 1 to 128 letters, digits, dots, dashes, underscores or colons. Other mesh names are changed to fit, and a repeated name gets a number. "Head" and "head" are two different parts.

`asset.parts[name]` holds:

| Field | Meaning |
|---|---|
| `parent` | The part above, or null. A part moves with its parent, and hiding a part hides everything below it. |
| `matrix` | Affine 4x4 matrix from the space of the part to the space of its parent. Right-handed, +Y up, meters. |
| `meshes` | IDs of its native meshes. A group has none. Each mesh belongs to exactly one part. |
| `pivot` | The point in the space of the part around which relative transforms turn. |
| `visible` | Whether it shows, as long as every part above it shows too. |
| `semantic`, `side` | What the author says it is. Side is left, right, center or unknown. Nothing is guessed from the shape. |
| `attachments` | Named points in the space of the part, each with an optional target part. |
| `evidence` | SHA-256 of the original files it comes from. Their bytes are in `asset.evidence`. |

## Edits

| Function | What it does |
|---|---|
| `transform_part(asset, part, matrix, relative=False)` | Sets the matrix. With `relative`, applies it around the pivot on top of the present one. |
| `reparent_part(asset, part, parent, preserve_world=True)` | Moves a part below another one. It stays in place unless `preserve_world` is false. |
| `group_parts(asset, new, parts, parent=None)` | Puts parts under a new part without a mesh. They stay in place. |
| `set_visibility(asset, part, visible)` | Shows or hides a part. |
| `label_part(asset, part, semantic=, side=, pivot=, attachments=)` | Sets the given fields and leaves the others. |
| `duplicate_part(asset, part, new)` | Copies a part and everything below it. The copies below are named `new:old name`. |
| `replace_part(asset, part, meshes, material=None, evidence=(), fixture=False)` | Gives a part other meshes, in the space of the part. |
| `split_part(asset, part, {new: [triangle numbers]})` | Cuts one mesh into new parts below the old one. Every triangle goes to exactly one piece. |
| `combine_parts(asset, parts, new)` | Joins parts with the same parent, visibility and material into one mesh. |
| `change_material(asset, part, material)` | Gives the meshes of a part a glTF material. Other parts keep theirs. |

- **Replacing:** the new meshes take the material that the part has now, because a slot number from another file means nothing here. Choose another slot of this model with `material`. Slots are entries of `asset.geometry.materials`.
- **Splitting:** the pieces keep labels, pivot, normals, UVs, colors and morphs. Attachments stay on the old part, which becomes the group above the pieces. Vertices that no triangle uses are left out.
- **Combining:** vertex attributes, morph targets and their default weights have to match, so nothing is dropped. The pivot goes back to the origin. Labels stay if all parts agree. Attachments move along, and a name that two parts use gets a number.
- **Stretched parents:** a part that is turned under a parent stretched along one axis can end up slanted after `reparent_part` or `group_parts`. It stays exactly in place, but its matrix can no longer be written as move, turn and scale.

A part that is hidden, moved or relabelled gets another value in `part_signatures(asset)`, and so does every part below that it moves or hides. Compare signatures to see which parts an edit changed. They also cover the mesh data, the material and the pixels of its textures.

`asset.history` lists the version, the operation, and the parts named and created for the latest 1,000 edits. It drops the oldest earlier if they name more than 20,000 parts together.

## Test fixtures

A model that contains test material is marked with `asset.fixture`. Pass `fixture=True` to `create_asset` or `replace_part` when the source is a fixture, for example from `report['fixture']` of an import. No edit takes the mark off, and a saved model keeps it. One marked mesh marks the whole model.

## Saved revisions

`save_asset(asset, folder)` writes a new folder and never changes an existing one. It loads the result and compares it before the folder appears. The folder holds `semantic.json`, the native geometry and the original files. `load_asset(folder)` checks every hash and every field, so a damaged or edited folder is refused.

The hashes show damage. They don't prove who made the model, and nothing here is a review or an approval.

`semantic.json` has `schema_version` 1. A later version of this code may accept more, but will always load what it accepts now.

## Limits

- 4,096 parts, 128 levels, and 128 attachments for each part.
- 1,000,000 vertices, 2,000,000 triangles and 2 GiB of estimated working memory, as for all native geometry.
- Original files: 256 MiB together. One file may use all of it.
- A saved model has room for 10,000 arrays. Positions, triangles, each attribute, each morph array and each image are one array, so 3,333 meshes with normals fit.
- No skins, bones or animation. Keep those in the rig tools.
- `asset.geometry` and `asset.parts` can be changed directly, but then nothing counts the version. `validate_asset(asset)` says whether the result is still valid.

## Check it

```bash
python -m unittest discover -s tests -p test_model3d_semantic.py
```

The tests compare points in space before and after each edit, damage saved files in every field, and keep the source revision unchanged. They don't judge how a model looks.

This is one part of [#47](https://github.com/CompleteTech-Skills/creative-studio/issues/47). Exporting the tree of parts, poses, links to character identity and drawings, and textures are separate work.
