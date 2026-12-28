"""Compute transient body visibility selections for validated wardrobe loadouts.

Selections contain references to the base rig's meshes and weights, not a new
RigAsset or a validated, saved rig. Treat the referenced objects as read-only.
Only supplied tags participate; omitted mesh IDs have no tags.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from rig_errors import require
from wardrobe_contracts import validate_loadout


@dataclass
class VisibilitySelection:
    """Retained meshes and weights, and equipped slots hiding each omitted mesh."""
    meshes: list
    weights: dict
    hidden_by_slot: dict


def resolve_visibility(rig, loadout, items, body_tags):
    """Select base meshes by authored tags after validating pinned equipment.

    body_tags maps existing body mesh IDs to lists or tuples of tag strings.
    Hidden slot lists follow loadout order; mesh and weight order follows the
    base geometry. Unweighted retained meshes remain in the mesh selection.
    This function neither modifies the rig nor checks rig validity or identity.
    """
    validate_loadout(loadout, items)
    require(isinstance(body_tags, Mapping), 'WARDROBE_BODY_TAGS',
            'Body tags must map mesh IDs to tag lists.', stage='wardrobe')
    mesh_ids = {mesh.id for mesh in rig.geometry.meshes}
    for mesh_id, tags in body_tags.items():
        require(mesh_id in mesh_ids, 'WARDROBE_MESH_ID',
                'Body tags reference an unknown mesh ID.', stage='wardrobe')
        require(isinstance(tags, (list, tuple)) and
                all(isinstance(tag, str) and tag for tag in tags),
                'WARDROBE_BODY_TAGS', 'Body tags must be nonempty strings in a list.', stage='wardrobe')
    by_id = {(item['id'], item['version']): item for item in items}
    masks = [(entry['slot_id'], set(by_id[(entry['item_id'], entry['item_version'])]['occluded_body_tags']))
             for entry in loadout['equipped']]
    meshes, weights, hidden = [], {}, {}
    for mesh in rig.geometry.meshes:
        tags = set(body_tags.get(mesh.id, ()))
        slots = [slot for slot, mask in masks if tags & mask]
        if slots:
            hidden[mesh.id] = slots
        else:
            meshes.append(mesh)
            if mesh.id in rig.weights:
                weights[mesh.id] = rig.weights[mesh.id]
    return VisibilitySelection(meshes, weights, hidden)
