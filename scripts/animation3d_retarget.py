"""Rest-relative Animation3D pose adaptation through the native rig solver."""
from copy import deepcopy
from pathlib import Path
import math

from animation3d_contracts import KINDS, validate_contract
from rig_errors import object_hash, require, safe_path, sha256
from rig_contracts import validate_contract as validate_native_contract
from rig_models import load_rig
from rig_retarget import build_retarget_profile, retarget_pose as native_retarget_pose
from rig_skeleton import evaluate_fk, validate_skeleton


def _native_rig(asset, base_directory, skeleton_digest):
    root = Path(base_directory).resolve()
    path = safe_path(root, asset['path'], exists=True)
    require(path.name == 'rig.json' and sha256(path) == asset['sha256'],
            'ANIMATION_RETARGET_RIG', 'Rig reference must pin exact native rig.json bytes.', stage='animation3d')
    rig = load_rig(path.parent)
    validate_skeleton(rig.skeleton, rig.manifest['limits'])
    require(rig.manifest['id'] == asset['id'] and rig.manifest['version'] == asset['version'],
            'ANIMATION_RETARGET_IDENTITY', 'Loaded rig identity differs from the document.', stage='animation3d')
    require(object_hash(rig.skeleton) == skeleton_digest,
            'ANIMATION_RETARGET_SKELETON', 'Canonical skeleton document digest differs.', stage='animation3d')
    return rig


def retarget_pose(document, source_pose, *, base_directory):
    """Return a detached target pose, measured root displacement, profile and omissions.

    The base directory resolves both native rig paths. Only the native rest-relative
    pose case is supported; clips, IK correction and contact promises stay outside.
    """
    validate_contract(document)
    require(document['kind'] == KINDS['retarget'], 'ANIMATION_RETARGET_KIND', 'Expected Animation3D retarget document.', stage='animation3d')
    require(document['source_rest_pose'] == 'native' and document['target_rest_pose'] == 'native',
            'ANIMATION_RETARGET_REST', 'Only explicit native rest identities are supported.', stage='animation3d')
    require(document['root_policy'] == 'scale_to_target' and document['scale_policy'] == 'height_ratio',
            'ANIMATION_RETARGET_POLICY', 'Only scale-to-target height-ratio root motion is representable.', stage='animation3d')
    require(not document['preserve_end_effectors'] and not document['preserve_contacts'],
            'ANIMATION_RETARGET_CONTACT', 'Contact and end-effector preservation are unsupported.', stage='animation3d')
    source = _native_rig(document['source_rig'], base_directory, document['source_skeleton_signature'])
    target = _native_rig(document['target_rig'], base_directory, document['target_skeleton_signature'])
    mapping = {}
    for item in document['mappings']:
        require(item.get('weight', 1) == 1 and item['mode'] == 'full_transform',
                'ANIMATION_RETARGET_MAPPING', 'Weighted or partial-channel mappings are unsupported.', stage='animation3d')
        require(item['source_bone'] not in mapping, 'ANIMATION_RETARGET_MAPPING', 'Duplicate source bone mapping.', stage='animation3d')
        mapping[item['source_bone']] = item['target_bone']
    omissions_policy = document['missing_bone_policy']
    profile = build_retarget_profile(source, target, partial=omissions_policy != 'error')
    require(mapping == profile['mapping'], 'ANIMATION_RETARGET_MAPPING', 'Requested mapping differs from the native semantic mapping.', stage='animation3d')
    for item in document['mappings']:
        actual = profile['orientation_offsets'][item['source_bone']]
        require(max(abs(a-b) for a,b in zip(actual, item['rotation_offset'])) <= 1e-5,
                'ANIMATION_RETARGET_OFFSET', 'Requested rest offset is not representable by the native profile.', stage='animation3d')
        source_bone = next(b for b in source.skeleton['bones'] if b['id'] == item['source_bone'])
        target_bone = next(b for b in target.skeleton['bones'] if b['id'] == item['target_bone'])
        expected_scale = profile['root_scale'] if item['source_bone'] == source.skeleton['root'] else target_bone['length'] / source_bone['length']
        scale = item.get('translation_scale', [expected_scale]*3)
        require(max(abs(x-expected_scale) for x in scale) <= 1e-6,
                'ANIMATION_RETARGET_SCALE', 'Per-axis translation scale is unsupported.', stage='animation3d')
    validate_native_contract(source_pose, 'Pose')
    require(source_pose['rig_version'] == source.skeleton['version'], 'ANIMATION_RETARGET_POSE_VERSION',
            'Source pose is stale for the loaded native skeleton.', stage='animation3d')
    require(not source_pose.get('contacts'), 'ANIMATION_RETARGET_CONTACT', 'Pose contact promises cannot be retargeted.', stage='animation3d')
    result = native_retarget_pose(source, target, deepcopy(source_pose), profile)
    validate_native_contract(result, 'Pose')
    require(result['rig_version'] == target.skeleton['version'], 'ANIMATION_RETARGET_POSE_VERSION',
            'Retargeted pose does not match the target skeleton version.', stage='animation3d')
    evaluate_fk(target.skeleton, result)
    omissions = deepcopy(profile['omissions'])
    if omissions_policy == 'error':
        require(not omissions, 'ANIMATION_RETARGET_MISSING', 'Native profile omits mapped bones.', stage='animation3d')
    rest_world = evaluate_fk(target.skeleton)
    posed_world = evaluate_fk(target.skeleton, result)
    root = target.skeleton['root']
    displacement = [float(posed_world[root][i, 3] - rest_world[root][i, 3]) for i in range(3)]
    require(all(math.isfinite(x) for x in displacement), 'ANIMATION_RETARGET_NUMERICAL', 'Root displacement is nonfinite.', stage='animation3d')
    return {'pose': deepcopy(result), 'root_displacement': displacement, 'profile': deepcopy(profile), 'omissions': omissions}
