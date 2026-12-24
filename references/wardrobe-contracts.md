# Wardrobe contracts

Two strict, versioned records describe wearables that several characters can share. A
`wardrobe-item` says how one mesh sits on one bone of the body it was made for. A
`wardrobe-loadout` says which items one rig wears. These contracts only validate records.
Resizing, skin weights, clearance and equipping are separate work, and nothing here opens
a mesh or a rig.

```python
from wardrobe_contracts import check_loadout_items, read_contract

loadout = read_contract('loadout.json')
items = {slot: read_contract(entry['item']['manifest']['path'])
         for slot, entry in loadout['slots'].items()}
check_loadout_items(loadout, items)
```

Validation needs `requirements-rig.txt`. Failures raise `RigError` with a `WARDROBE_*` or
`RIG_*` code. Definitions live in `scripts/wardrobe_contracts.py`. `python
scripts/generate_schemas.py` writes the matching `profiles/wardrobe-*.schema.json` files.

## `wardrobe-item`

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
  "reference_bone": {"role": "head", "span_m": 0.25, "girth_m": 0.58},
  "mesh_to_bone": {"translation_m": [0, 0.12, 0], "rotation": [0, 0, 0, 1]},
  "binding_mode": "rigid_socket",
  "push_direction": "radial",
  "fit_padding_m": 0.005,
  "max_overlap_volume_cm3": 0.01,
  "occluded_body_tags": ["hair_top"]
}
```

- `mesh` is one GLB in the canonical coordinates, so its hash covers the geometry.
- `slot_id` is `helmet`, `chest`, `pauldron_left`, `pauldron_right`, `backpack`, `belt`,
  `cape`, `hand_left` or `hand_right`. Left and right are the character's own.
- `archetype` is the rig's `archetype`, such as `humanoid`, `quadruped` or `robotic`.
  Custom archetypes are allowed, so an unknown name is not an error.
- `reference_bone` describes the body the mesh was made for. `role` is the bone's `role` in
  the rig. `span_m` is its length from head to tail. `girth_m` is the circumference of the
  body around the middle of that bone, or null when it was not measured. A fitter compares
  these with the target rig to find the scale.
- `mesh_to_bone` places the mesh, at its original size, in the frame of the reference bone.
  That frame is `rig_math.bone_matrix(head, tail, roll)`: its origin is the bone's head and
  its +Y axis points to the tail. It does not use the joint axes of an imported rig, which
  can point anywhere.
- `binding_mode` is `rigid_socket` for an item that follows one bone, or `skinned_transfer`
  for a garment that takes skin weights from the body.
- `push_direction` says which way the item moves when it needs more room. See below.
- `fit_padding_m` is the gap to keep between the body and the item. It cannot be negative.
- `max_overlap_volume_cm3` is the largest overlap with the body that still counts as none, to
  allow for rounding. See Clearance.
- `occluded_body_tags` names body parts to hide while the item is worn. A tag is compared
  with the `region` of a body mesh. The list can be empty.

### Push direction

The record names a rule and never a signed axis, because the sign depends on the target rig.

| `push_direction` | Outward means |
| --- | --- |
| `lateral` | Along X, away from the midline: the sign of the target bone's head `x` |
| `radial` | Away from the target bone's head-to-tail axis, at each point |
| `up`, `forward`, `back` | Canonical +Y, +Z or -Z, whatever the bone |

A fitter must not assume +X or read the sign from the slot name. The humanoid's left arm is
at negative X, while the robotic template's `jaw.left` is at positive X.

`helmet`, `chest`, `backpack`, `belt` and `cape` sit on the midline, where `x` has no useful
sign, so they cannot use `lateral`. If a sided slot's target bone turns out to lie on the
midline, a fitter must report that rather than pick a side.

### Clearance

Overlap is the volume shared by the closed body mesh and the closed item mesh, as a solid
boolean such as `manifold3d` measures it or ray-parity sampling estimates it. The item clears the body when
that volume is at most `max_overlap_volume_cm3`. The normal of the nearest body vertex is not a valid test: near the end caps of an arm it
can report a collision where the shared volume is zero.

A shared volume of zero does not show that `fit_padding_m` is kept, because touching
surfaces share no volume either. The gap is the shortest distance between the two surfaces.
An open mesh, such as a single-layer cape, has no volume, so its overlap is unknown until it
is closed. It must not be reported as zero.

## `wardrobe-loadout`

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
- `offset` moves the fitted item in the same bone frame, for this character only. Each axis
  is limited to 1 m. Null means no change.

A slot can hold one item, and an item can fill one slot. `read_contract` refuses a file that
lists a slot twice. A plain JSON parser would silently keep the last entry.
`check_loadout_items` also refuses an item in a slot or on an archetype it was not made for.

Both records may carry `extensions`, a list of namespaced payload files as in the Model3D
records. Every path is relative and portable, and each file has its own path. Validation
does not compare a file with its declared hash; the code that opens the file must do that.
