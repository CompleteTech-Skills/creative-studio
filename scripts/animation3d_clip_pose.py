"""Evaluate one Animation3D clip sample through native rig pose owners."""
from copy import deepcopy

from animation3d_contracts import KINDS, validate_contract
from animation3d_registry import sample_track
from animation3d_time import frame_position
from rig_errors import RigError, object_hash, require
from rig_skeleton import neutral_pose


def animation3d_clip_pose(rig, clip, time, registry):
    """Return a fresh, checked native pose for ``clip`` at an exact source time.

    The adapter composes local bone channels and morph weights. It deliberately
    does not perform root extraction, coordinate conversion, constraints, IK,
    contact solving, blending, playback looping, or rendering.
    """
    validate_contract(clip)
    require(clip['kind'] == KINDS['clip'], 'ANIMATION_CLIP',
            'Expected an Animation3D clip.', stage='animation3d')
    position = frame_position(time)
    duration = frame_position({'frame': clip['duration_frames']})
    require(0 <= position <= duration, 'ANIMATION_TIME',
            'Clip sample must be within the source interval including frame N.', stage='animation3d')
    require(registry.root == rig.root.resolve(), 'ANIMATION_BINDING',
            'Registry and native rig must refer to the same rig directory.', stage='animation3d')
    native_entries = [entry for entry in registry.document['entries']
                      if entry['target']['kind'] in ('bone', 'morph')]
    require(bool(native_entries), 'ANIMATION_REGISTRY',
            'Registry has no native rig target to verify.', stage='animation3d')
    registry.resolve(native_entries[0]['target'])

    binding = clip.get('rig_binding')
    if binding is not None:
        require(binding['kind'] == 'rig' and binding['id'] == rig.manifest['id']
                and binding['version'] == rig.manifest['version'], 'ANIMATION_BINDING',
                'Clip rig binding does not match the native rig.', stage='animation3d')
        from rig_errors import safe_path, sha256
        bound_path = safe_path(registry.root, binding['path'], exists=True)
        require(bound_path == (registry.root / 'rig.json').resolve()
                and sha256(bound_path) == binding['sha256'], 'ANIMATION_BINDING',
                'Clip rig binding does not match the registered native rig source.', stage='animation3d')
    if 'skeleton_signature' in clip:
        require(clip['skeleton_signature'] == object_hash(rig.skeleton), 'ANIMATION_BINDING',
                'Clip skeleton signature does not match the native rig.', stage='animation3d')

    root = clip['root_motion']
    require(not root['enabled'], 'ANIMATION_UNSUPPORTED',
            'Root motion extraction is not implemented by this evaluator.', stage='animation3d')
    require(not clip['constraints'] and not clip['procedural_modifiers'] and not clip['contacts'],
            'ANIMATION_UNSUPPORTED',
            'Constraints, procedural modifiers and contacts need an implemented solver.', stage='animation3d')

    pose = neutral_pose(rig.skeleton, clip['id'] + '-pose')
    actor_ids = set()
    for track in clip['tracks']:
        target = track['target']
        require(target['kind'] in ('bone', 'morph'), 'ANIMATION_OWNER',
                'Clip pose evaluation supports only native bone and morph targets.', stage='animation3d')
        require(track.get('coordinate_space', 'local') == 'local', 'ANIMATION_SPACE',
                'Clip pose evaluation supports local channels only.', stage='animation3d')
        actor_ids.add(target['actor_id'])
        registry._validated_track_entry(track, clip['duration_frames'])
        value = sample_track(track, time, registry)
        if target['kind'] == 'bone':
            pose['bones'].setdefault(target['bone_id'], {})[target['property']] = deepcopy(value)
        else:
            pose['morphs'].setdefault(target['mesh_id'], {})[target['morph_id']] = deepcopy(value)
    require(len(actor_ids) <= 1, 'ANIMATION_ACTOR',
            'A clip pose must address one actor.', stage='animation3d')
    if actor_ids:
        actor_id = next(iter(actor_ids))
        require(all(entry['target'].get('actor_id') == actor_id for entry in native_entries),
                'ANIMATION_ACTOR', 'Registry contains targets for more than one actor.', stage='animation3d')

    # This validates pose channels, native joint limits and real skinned output.
    try:
        from animation3d_poses import validate_pose
    except ImportError as exc:
        raise RigError('ANIMATION_DEPENDENCY',
                       'Install requirements-rig.txt in the optional 3D environment before evaluating clips.',
                       stage='animation3d') from exc
    return validate_pose(rig, pose)
