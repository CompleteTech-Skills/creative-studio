# Wardrobe contracts

Two strict, versioned records describe wearables that several characters can share. A
`wardrobe-item` says how one mesh sits on one bone of the body it was made for. A
`wardrobe-loadout` says which items one rig wears. The contract functions validate records.
Fitting, skin-weight transfer, clearance and equipping are separate from record validation.

Version 1 supports two formats. Both `validate_contract` and `read_contract` accept
either format. Each generated schema requires exactly one of the two shapes.
Keep all records in a loadout in the same format. Write `schema_version` as the
integer `1`. Project records also accept its exact decimal equivalent `1.0` at
runtime. Standalone records require the integer spelling.

- **Project records** use mesh byte counts, rest placement and a `slots` map with
  manifest references. Use `check_loadout_items(loadout, items_by_slot)`.
- **Standalone records** use an ID and version on the mesh and an `equipped` list
  on the loadout. Both records include `coordinate_system`. The loadout pins each
  item by ID, version and `rig_errors.object_hash(item)` over the complete record.
  Use `validate_loadout(loadout, items)` with a list or tuple of standalone items.
  Each `socket_offset` uses local socket axes, meters and an XYZW unit quaternion
  in `rotation_xyzw`. These records lack the rest placement needed for fitting.

## Project records

Choose one explicit project root. Every wardrobe path is relative to that root, including
the loadout's rig and item manifests, each item's mesh, and extension payloads in either
record. For example, `items/helmet.json` refers to `items/helmet.glb` from the project root.
Use portable NFC paths with at most 255 UTF-8 bytes per component. Give each directory
one spelling, including its capitalization. Within a record, file paths must be unique
ignoring case. Across the loadout and its items, `check_loadout_items` allows a shared
file only if the path, byte count and SHA-256 agree. Pass the project-relative
`loadout_path` so the loadout file itself is reserved in the same tree and cannot
be shared. A file cannot also be a directory.

Each rig or item manifest may be at most 32 MiB. Meshes and extension payloads
may be up to 256 MiB each. The caller must verify the exact byte count and SHA-256
before using a referenced file.
When opening `rig.json`, also validate the native rig manifest and compare its `id`,
`version` and `archetype` with the loadout's `rig` entry. `check_loadout_items` checks
items against the declared archetype.

This example checks the loadout and its referenced JSON manifests. It leaves the rig's
dependent files to the native rig loader. `decode_contract` and `read_contract`
check JSON numbers against the wardrobe field bounds before rounding to floats.
Schema versions and byte counts must be exact integers.

```python
from hashlib import sha256

from rig_contracts import validate_contract as validate_rig_contract
from rig_errors import MAX_JSON_BYTES, decode_json, open_payload, require
from wardrobe_contracts import check_loadout_items, decode_contract


def read_pinned_manifest(project_root, reference):
    path = reference['path']
    with open_payload(project_root, path, profile='scene3d') as (stream, info):
        size = info.st_size
        require(size <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'Manifest is too large.', asset=path)
        payload = stream.read(size + 1)
    require(len(payload) == size == reference['bytes'], 'WARDROBE_BYTES',
            'Manifest byte count does not match.', asset=path)
    require(sha256(payload).hexdigest() == reference['sha256'], 'WARDROBE_HASH',
            'Manifest SHA-256 does not match.', asset=path)
    return payload


def read_loadout_manifests(project_root, loadout_path):
    with open_payload(project_root, loadout_path, profile='scene3d') as (stream, _):
        payload = stream.read(MAX_JSON_BYTES + 1)
    loadout = decode_contract(payload)
    require(loadout['kind'] == 'wardrobe-loadout' and 'slots' in loadout,
            'WARDROBE_KIND', 'Expected a project wardrobe loadout.')
    rig_ref = loadout['rig']
    rig = validate_rig_contract(decode_json(read_pinned_manifest(project_root, rig_ref['manifest'])), 'Rig')
    for field in ('id', 'version', 'archetype'):
        require(rig[field] == rig_ref[field], 'WARDROBE_MISMATCH',
                f'Rig {field} does not match the loadout.', expected=rig_ref[field], observed=rig[field])
    items = {slot: decode_contract(read_pinned_manifest(project_root, entry['item']['manifest']))
             for slot, entry in loadout['slots'].items()}
    check_loadout_items(loadout, items, loadout_path=loadout_path)
    return loadout, rig, items
```

Validation needs `requirements-rig.txt`. Failures raise `RigError` with a `WARDROBE_*` or
`RIG_*` code. Definitions live in `scripts/wardrobe_contracts.py`. `python
scripts/generate_schemas.py` writes the matching `profiles/wardrobe-*.schema.json` files.

## Project `wardrobe-item`

```json
{
  "schema_version": 1,
  "kind": "wardrobe-item",
  "id": "steel-helmet",
  "version": "1.0.0",
  "coordinate_system": {
    "handedness": "right", "right": "+X", "up": "+Y", "forward": "+Z", "unit": "meter",
    "angles": "radian", "quaternion": "XYZW", "matrices": "column-vectors", "time": "second"
  },
  "mesh": {
    "path": "items/helmet.glb",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "bytes": 20480
  },
  "slot_id": "helmet",
  "archetype": "humanoid",
  "reference_bone": {"role": "head", "direction": [0, 1, 0], "span_m": 0.25, "girth_m": 0.58},
  "mesh_to_bone": {"translation_m": [0, 0.12, 0], "rotation": [0, 0, 0, 1]},
  "binding_mode": "rigid_socket",
  "push_direction": "radial",
  "fit_padding_m": 0.005,
  "max_overlap_volume_cm3": 0.01,
  "occluded_body_tags": ["hair_top"]
}
```

- `mesh` must be a self-contained GLB in canonical coordinates. Its hash covers only
  the GLB bytes. For example, changing an external buffer could change the geometry
  without changing the hash. The mesh reader must reject external resources before loading
  them, including buffer and image files referenced by URI. Record validation never opens
  the mesh.
- `slot_id` is `helmet`, `chest`, `pauldron_left`, `pauldron_right`, `backpack`, `belt`,
  `cape`, `hand_left` or `hand_right`. Left and right are the character's own.
- `archetype` is the rig's `archetype`, such as `humanoid`, `quadruped` or `robotic`.
  Custom archetypes are allowed, so an unknown name is not an error.
- `reference_bone` describes the body the mesh was made for. `role` is the bone's `role` in
  the rig. `direction` is the unit vector from the rest head to the rest tail in canonical
  axes. Its length must be within `1e-6` of one. `span_m` is the head-to-tail length.
  `girth_m` is the body's circumference around the middle of that bone, or null when it was
  not measured. A fitter compares span and girth with the target rig to find the scale.
- `mesh_to_bone` places the original-size mesh with the reference rest head as the origin
  and the canonical X, Y and Z axes as the basis. Bone roll and imported joint axes play no
  part in this placement.
- `binding_mode` is `rigid_socket` for an item that follows one bone, or `skinned_transfer`
  for a garment that takes skin weights from the body.
- `push_direction` says which way the item moves when it needs more room. See below.
- `fit_padding_m` is the gap to keep between the body and the item. It cannot be negative.
- `max_overlap_volume_cm3` is the largest overlap with the body that still counts as none, to
  allow for rounding. See Clearance.
- `occluded_body_tags` names body parts to hide while the item is worn. A tag is compared
  with the `region` of a body mesh. The list can be empty.

### Rest placement

Use the shortest rotation `A` from the normalized reference direction to the normalized
target rest direction. Refuse a target more than 179 degrees away. At 180 degrees the
shortest rotation has no unique axis, and near 180 degrees that axis is sensitive to small
changes in the target. A target bone needs distinct head and tail positions to give a direction.

```python
from math import cos, radians

from rig_errors import require
from rig_math import qbetween, qmatrix, unit, vector


def rest_alignment(reference_direction, target_head, target_tail):
    reference = unit(reference_direction)
    target = unit(vector(target_tail) - vector(target_head))
    require(reference @ target >= cos(radians(179)), 'WARDROBE_ALIGNMENT',
            'Target rest direction is more than 179 degrees from the reference.')
    return qmatrix(qbetween(reference, target))
```

For a mesh point `p` in canonical coordinates, use the column-vector formula
`target_head + A @ (R_offset @ (S @ (R_mesh @ p + t_mesh)) + t_offset)`.
`R_mesh` and `t_mesh` are the rotation and translation from `mesh_to_bone`. `S` is the
fit scale expressed in the reference placement axes, or the identity if no scale is needed.
`R_offset` and `t_offset` are the loadout offset rotation about the head and translation in
meters, applied after scaling and before alignment. A null offset gives identity rotation
and zero translation.

### Push direction

The record names a rule and never a signed axis, because the sign depends on the target rig.

| `push_direction` | Outward means |
| --- | --- |
| `lateral` | Along X, away from the midline: the sign of the target bone's head `x` |
| `radial` | Away from the target bone's head-to-tail axis, at each point |
| `up`, `forward`, `back` | Canonical +Y, +Z or -Z, whatever the bone |

A fitter must not assume +X or read the sign from the slot name. The humanoid's left arm is
at negative X, while the robotic template's `jaw.left` is at positive X.

`helmet`, `chest`, `backpack`, `belt` and `cape` sit on the midline and cannot use `lateral`.
For a sided slot, treat a target bone head with `abs(x) <= 1e-6` m as on the midline and
report that case before taking the sign.

```python
from rig_errors import require


def lateral_sign(head_x):
    require(abs(head_x) > 1e-6, 'WARDROBE_PUSH_DIRECTION',
            'The target bone head is on the midline.')
    return -1 if head_x < 0 else 1
```

### Clearance

Overlap is the volume shared by the closed body mesh and the closed item mesh, as a solid
boolean such as `manifold3d` measures it or ray-parity sampling estimates it. The item clears the body when
that volume is at most `max_overlap_volume_cm3`. The normal of the nearest body vertex is not a valid test: near the end caps of an arm it
can report a collision where the shared volume is zero.

A shared volume of zero does not show that `fit_padding_m` is kept, because touching
surfaces share no volume either. The gap is the shortest distance between the two surfaces.
An open mesh, such as a single-layer cape, has no volume, so its overlap is unknown until it
is closed. It must not be reported as zero.

These limits cover each item against the body. Checking overlap between worn items is the
outfit assembler's responsibility.

## Project `wardrobe-loadout`

```json
{
  "schema_version": 1,
  "kind": "wardrobe-loadout",
  "id": "explorer",
  "version": "1.0.0",
  "rig": {
    "id": "milo", "version": "1.2.0", "archetype": "humanoid",
    "manifest": {
      "path": "milo/rig.json",
      "sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "bytes": 40960
    }
  },
  "slots": {
    "helmet": {
      "item": {
        "id": "steel-helmet", "version": "1.0.0",
        "manifest": {
          "path": "items/helmet.json",
          "sha256": "2222222222222222222222222222222222222222222222222222222222222222",
          "bytes": 1024
        }
      },
      "offset": {"translation_m": [0, 0.004, 0], "rotation": [0, 0, 0, 1]}
    }
  }
}
```

- `rig` names one exact native `rig.json`.
- `slots` maps an occupied slot to its item. Leave out an empty slot. An empty map means
  that nothing is worn.
- `offset` adjusts the item for this character in the same head-relative canonical axes as
  `mesh_to_bone`, before the shortest rotation to the target. Each translation axis is
  limited to 1 m. Null means no change.

A slot can hold one item, and an item can fill one slot. `read_contract` refuses a file that
lists a slot twice. A plain JSON parser would silently keep the last entry.
`check_loadout_items` also refuses an item in a slot or on an archetype it was not made for.

Both records may carry `extensions`, a list of namespaced payload files as in the Model3D
records. Resolve them from the same project root as the rig, item manifests and meshes.
