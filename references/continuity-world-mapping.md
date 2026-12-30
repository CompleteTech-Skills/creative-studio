# Continuity world mapping

`scripts/continuity_world_mapping.py` maps the persistent entities and concrete
shot instances named by a continuity link to nodes in two Scene3D scenes. It
returns canonical world placements and deterministic diagnostics without editing
the input records or scenes.

## Call

```python
from continuity_world_mapping import map_link_world

result = map_link_world(
    entities, link, outgoing_scene, incoming_scene,
    outgoing_bindings, incoming_bindings,
    outgoing_source=outgoing_scene_ref,
    incoming_source=incoming_scene_ref,
    tolerance=1e-6,
)
```

`entities` is a sequence of continuity entity records containing both sides of
the link's `entity_mapping`. The link map associates outgoing entity IDs with
incoming entity IDs. Each binding has exactly these fields:

```python
{
    'entity_id': 'entity-a',
    'instance_id': 'shot-instance-a',
    'shot_id': 'shot-a',
    'node_id': 'scene-node-a',
    'physically_present': True,
}
```

The outgoing binding's `shot_id` must match `link.outgoing_shot_id`; the
incoming binding's must match `link.incoming_shot_id`. `instance_id` must be
listed by that entity's `shot_instance_ids`. Bindings resolve nodes by stable
Scene3D node ID; node names are ignored. `outgoing_source` and `incoming_source`
are continuity source-reference records for the respective scene files.
`tolerance` is a finite, nonnegative distance in meters.

The result contains `world_id`, sorted `placements`, sorted `diagnostics`, and
source references for the link and both scenes. Each placement has outgoing and
incoming records with `position`, `physically_present`, inherited `visible`, and
source references identifying its scene, node, instance and entity. Placement
positions use the outgoing continuity world's canonical right-handed, +Y-up
meter coordinates.

## Transform and diagnostics

Both scenes are evaluated with `scene3d_math.evaluate_transforms`, which uses
`parent_world × local`. The outgoing node's world position is already in the
continuity world basis. `link.scene_mapping` is applied to the incoming scene's
world position to convert it into the outgoing/world coordinate system. The
link transform must be representable by continuity TRS without shear or loss.
Both link endpoints and all mapped entities must agree on the world ID. Scene
coordinates must be canonical meter coordinates; pixel coordinates are rejected
rather than implicitly converted.

Diagnostics include `duplicate_instance_assignment`,
`ambiguous_instance_assignment`, `unmapped_location`, and
`unexplained_displacement`. A displacement is reported when the mapped positions
differ by more than `tolerance`. Link exceptions are not interpreted to suppress
or authorize that diagnostic. Invalid or incompatible world data, malformed
bindings, invalid source references, and transforms that cannot be represented
faithfully are rejected with a mapping error.

Physical presence comes from the binding's `physically_present` value and is
independent of Scene3D visibility. An invisible node can still represent an
entity physically present in the world; inherited visibility is returned as
separate evaluated scene state and does not remove a placement.

This helper covers mapping and discrepancy reporting only. Timeline ordering,
relocation policy, persistence/storage, exception policy and rendered visibility
remain with their respective owners. A detected displacement is not itself a
relocation decision or production approval.
