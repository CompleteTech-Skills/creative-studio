"""Bind verified decomposition cards to an editable native cutout rig."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rig_contracts import COORDINATES, DEFAULT_LIMITS, validate_contract
from rig_errors import object_hash
from rig_jobs import provenance as rig_provenance
from rig_models import RigAsset, save_geometry, save_weights
from rig_skeleton import skeleton_from_heads, validate_skeleton
from rig_skinning import validate_skin
from rig_models import SkinWeights


@dataclass
class CardRigAsset(RigAsset):
    """In-memory rig with decomposition evidence retained outside the Rig schema."""
    card_provenance: dict = field(default_factory=dict)
    source_components: dict = field(default_factory=dict)


def rig_from_cards(conversion) -> RigAsset:
    """Return an editable, rigidly bound native rig for a CardConversion.

    Card positions and textures remain untouched. Component pivots are world
    positions in canonical meters, so skeleton construction preserves them
    exactly while carrying the authored component parent graph.
    Source evidence and the component mapping live on the returned object.
    Manifest file references describe the in-memory data and are not published
    files; this function does not create a loadable run directory.
    """
    geometry = conversion.geometry
    provenance = conversion.provenance
    records = provenance.get('components')
    if not isinstance(records, list) or len(records) != len(geometry.meshes):
        raise ValueError('card conversion component records must match its meshes')
    by_id = {record.get('id'): record for record in records}
    if len(by_id) != len(records) or set(by_id) != {mesh.id for mesh in geometry.meshes}:
        raise ValueError('card conversion component IDs must uniquely match its meshes')
    missing = [record['id'] for record in records if record.get('pivot') is None]
    if missing:
        raise ValueError('missing recorded pivot for component(s): ' + ', '.join(missing))

    # Decomposition IDs are portable identifiers, so retaining them as bone
    # IDs makes the source relationship stable and directly inspectable.
    source_to_bone = {component_id: component_id for component_id in by_id}
    roots = [record for record in records if record.get('parent_id') is None]
    specs = []
    add_neutral_root = len(roots) > 1
    neutral_id = 'card-root'
    if add_neutral_root:
        if neutral_id in source_to_bone:
            raise ValueError('component ID collides with the neutral card rig root')
        # This nondeforming organizational bone is not part of any card skin.
        specs.append(dict(id=neutral_id, role='card-rig-root', parent=None,
                          head=[0., 0., 0.], tail=[0., 0.001, 0.], deform=False))

    # A short deterministic +Y tail gives each pivot bone a valid direction;
    # the head remains the exact recorded joint position.
    for record in records:
        parent_id = record.get('parent_id')
        if parent_id is not None and parent_id not in source_to_bone:
            raise ValueError('component parent is missing: ' + str(parent_id))
        pivot = np.asarray(record['pivot'], dtype=np.float64)
        if pivot.shape != (3,) or not np.isfinite(pivot).all():
            raise ValueError('component pivot must be a finite world-space 3D point: ' + record['id'])
        bone = source_to_bone[record['id']]
        parent = source_to_bone[parent_id] if parent_id is not None else (neutral_id if add_neutral_root else None)
        specs.append(dict(id=bone, role=bone, parent=parent, head=pivot.tolist(),
                          tail=(pivot + np.array([0., 0.001, 0.])).tolist(), deform=True))

    skeleton = skeleton_from_heads(specs, identifier='decomposition-card-skeleton',
                                   source='import-metadata',
                                   reference='Recorded component world pivot', confidence=1.)
    validate_skeleton(skeleton)
    from rig_skeleton import evaluate_fk
    rest = evaluate_fk(skeleton)
    weights = {}
    for mesh in geometry.meshes:
        bone_id = source_to_bone[mesh.id]
        indices = np.zeros((len(mesh.positions), 1), dtype=np.uint16)
        values = np.ones((len(mesh.positions), 1), dtype=np.float64)
        skin = SkinWeights(mesh.id, [bone_id], indices, values,
                           np.asarray([np.linalg.inv(rest[bone_id])]), method='rigid')
        validate_skin(skin, mesh, skeleton)
        weights[mesh.id] = skin

    component_map = {component_id: source_to_bone[component_id] for component_id in sorted(source_to_bone)}
    source = provenance['source']
    source_ref = dict(path=source['path'], sha256=source['sha256'])
    # Compute real native blob references for the in-memory manifest. They are
    # descriptive until a caller publishes the rig with save_rig.
    with TemporaryDirectory() as directory:
        descriptor = save_geometry(Path(directory), geometry, DEFAULT_LIMITS)
        skins = [save_weights(Path(directory), skin) for _, skin in sorted(weights.items())]
    manifest = dict(schema_version=1, kind='hatch-3d-rig', id='decomposition-cards', version='1.0.0',
                    revision=0,
                    character=dict(schema_version=1, id='decomposition-cards', version='1.0.0',
                                   identity_sha256=object_hash(source)),
                    source=dict(schema_version=1, **source_ref,
                                origin='procedural-fixture' if source['fixture'] else 'derived',
                                fixture=source['fixture'], attribution='See decomposition source evidence.',
                                dependencies=[source_ref.copy()]),
                    coordinate_system=deepcopy(COORDINATES), archetype='custom', geometry=descriptor,
                    skeleton=skeleton, skins=skins, controllers=dict(ik=[], constraints=[]),
                    facial=dict(schema_version=1, eyes=[], morph_targets={}, expressions={}),
                    attachments=[], animations=[], state_mapping={}, uncertainties=[],
                    provenance=rig_provenance('decomposition-cards',
                                              {'source': source['sha256'], 'decomposition': object_hash(provenance)}),
                    limits=dict(DEFAULT_LIMITS), review=dict(status='pending', receipts=[]), validation=[])
    validate_contract(manifest, 'Rig')
    return CardRigAsset(manifest, geometry, weights, card_provenance=deepcopy(provenance),
                        source_components=component_map)
