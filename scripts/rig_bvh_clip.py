"""Bridge decoded BVH motion to native skeletons and animation clips.

The bridge consumes :class:`rig_bvh.BvhMotion`; it never reopens or parses a
BVH file. Source joint frames are retained in the returned layout so compatible
native clips can be converted back without guessing a channel layout.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from rig_bvh import BvhMotion
from rig_contracts import DEFAULT_LIMITS, validate_contract
from rig_skeleton import validate_skeleton
from rig_errors import RigError, require
from rig_math import (IDENTITY_Q, bone_matrix, matrix_quaternion, qinverse,
                      qmatrix, qmul, quaternion)


@dataclass
class BvhNativeClip:
    skeleton: dict
    clip: dict
    name_map: dict[str, str]
    source_layout: dict


def _identifier(name: str, index: int) -> str:
    value = re.sub(r'[^A-Za-z0-9._:-]+', '-', name).strip('-.') or 'joint'
    if not value[0].isalnum():
        value = 'joint-' + value
    return value[:100] + (f'-{index}' if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', value) else '')


def _stable_ids(motion: BvhMotion) -> list[str]:
    ids, used = [], set()
    for index, joint in enumerate(motion.joints):
        base = _identifier(joint.name, index)
        candidate = base
        suffix = 1
        while candidate in used:
            candidate = f'{base[:115]}-{suffix}'
            suffix += 1
        used.add(candidate)
        ids.append(candidate)
    return ids


def _frames(motion: BvhMotion) -> list[np.ndarray]:
    """Choose a stable +Y bone frame toward a child or End Site."""
    result = []
    for index, joint in enumerate(motion.joints):
        direction = next((np.asarray(child.offset, dtype=float)
                          for child in motion.joints if child.parent == index and np.linalg.norm(child.offset) > 1e-8), None)
        if direction is None:
            direction = next((np.asarray(end, dtype=float) for end in joint.end_sites
                              if np.linalg.norm(end) > 1e-8), None)
        if direction is None:
            direction = np.array([0., 1., 0.])
        result.append(matrix_quaternion(bone_matrix([0., 0., 0.], direction)))
    return result


def _check_motion(motion: BvhMotion):
    require(isinstance(motion, BvhMotion), 'BVH_CLIP_INPUT', 'Expected decoded BvhMotion.')
    count = len(motion.joints)
    require(0 < count <= 256 and len(motion.times) > 1, 'BVH_CLIP_HIERARCHY',
            'Native clips require a nonempty hierarchy and at least two samples.')
    times = np.asarray(motion.times, dtype=float)
    require(times.ndim == 1 and np.isfinite(times).all() and times[0] == 0
            and np.all(np.diff(times) > 0), 'BVH_CLIP_TIMING', 'Sample times must start at zero and increase strictly.')
    step = np.diff(times)
    require(np.allclose(step, step[0], atol=1e-9, rtol=1e-7), 'BVH_CLIP_TIMING',
            'Native BVH clips require uniform sample spacing; resampling must be explicit.')
    require(math.isfinite(float(motion.frame_time)) and motion.frame_time > 0
            and np.allclose(step, motion.frame_time, atol=1e-9, rtol=1e-7), 'BVH_CLIP_TIMING',
            'Decoded frame time does not match sample times.')
    require(times[-1] > 0 and times[-1] <= DEFAULT_LIMITS['duration'], 'BVH_CLIP_DURATION',
            'Motion duration exceeds the native clip duration budget.')
    require(np.asarray(motion.translations).shape == (len(times), count, 3)
            and np.asarray(motion.rotations).shape == (len(times), count, 4)
            and np.isfinite(motion.translations).all() and np.isfinite(motion.rotations).all(),
            'BVH_CLIP_MOTION', 'Decoded motion arrays have invalid dimensions or values.')
    require(all(j.parent is None if i == 0 else j.parent is not None for i, j in enumerate(motion.joints)),
            'BVH_CLIP_HIERARCHY', 'Decoded hierarchy must have one root at index zero.')
    require(sum(j.parent is None for j in motion.joints) == 1, 'BVH_CLIP_HIERARCHY',
            'Decoded hierarchy must have one root.')


def bvh_to_native(motion: BvhMotion, *, rig_id='imported', skeleton_version='1.0.0', key_budget=None) -> BvhNativeClip:
    """Convert decoded local BVH motion into native skeleton and clip data."""
    _check_motion(motion)
    ids = _stable_ids(motion)
    count, frame_count = len(ids), len(motion.times)
    budget = DEFAULT_LIMITS['keyframes'] if key_budget is None else key_budget
    require(type(budget) is int and budget > 0, 'BVH_CLIP_BUDGET', 'Key budget must be a positive integer.')
    require(frame_count * count * 2 <= budget, 'BVH_CLIP_BUDGET', 'Native translation and rotation keys exceed the key budget.')
    frames = _frames(motion)
    inverse_frames = [qinverse(q) for q in frames]
    bones = []
    for index, joint in enumerate(motion.joints):
        parent_index = joint.parent
        parent_inverse = IDENTITY_Q if parent_index is None else inverse_frames[parent_index]
        offset = np.asarray(joint.offset, dtype=float)
        local_offset = qmatrix(parent_inverse) @ offset
        local_rotation = quaternion(qmul(parent_inverse, frames[index]))
        children = [i for i, child in enumerate(motion.joints) if child.parent == index]
        tail_local = (np.asarray(motion.joints[children[0]].offset, dtype=float) if children else
                      np.asarray(joint.end_sites[0], dtype=float) if joint.end_sites else np.array([0., .01, 0.]))
        if np.linalg.norm(tail_local) <= 1e-8:
            tail_local = np.array([0., .01, 0.])
        # Bone head/tail are world-space points in the rest skeleton.
        if parent_index is None:
            head = local_offset
            world_rotation = local_rotation
        else:
            parent = bones[parent_index]
            parent_world_rotation = qmatrix(parent['_world_rotation'])
            head = parent['_world_head'] + parent_world_rotation @ local_offset
            world_rotation = quaternion(qmul(parent['_world_rotation'], local_rotation))
        tail = head + qmatrix(world_rotation) @ tail_local
        length = float(np.linalg.norm(tail - head))
        if length <= 1e-8:
            tail = head + np.array([0., .01, 0.]); length = .01
        bone = dict(schema_version=1, id=ids[index], role=ids[index], parent=None if parent_index is None else ids[parent_index],
                    rest=dict(translation=local_offset.tolist(), rotation=local_rotation.tolist(), scale=[1., 1., 1.]),
                    head=head.tolist(), tail=tail.tolist(), length=length, roll=0., deform=True, mirror=None,
                    evidence=dict(source='import-metadata', reference='Decoded BVH joint hierarchy', confidence=1.))
        bone['_world_head'] = head
        bone['_world_rotation'] = world_rotation.tolist()
        bones.append(bone)
    for bone in bones:
        bone.pop('_world_head'); bone.pop('_world_rotation')
    skeleton = dict(schema_version=1, id='skeleton-' + re.sub(r'[^A-Za-z0-9._:-]+', '-', str(rig_id))[:110],
                    version=skeleton_version, root=ids[0], bones=bones)
    duration = float(motion.times[-1])
    nominal_fps = max(1, min(60, int(round(1. / motion.frame_time))))
    tracks = []
    for index, bone_id in enumerate(ids):
        parent = motion.joints[index].parent
        parent_inverse = IDENTITY_Q if parent is None else inverse_frames[parent]
        rest = np.asarray(bones[index]['rest']['translation'])
        tvalues, rvalues = [], []
        for frame in range(frame_count):
            delta = qmatrix(parent_inverse) @ np.asarray(motion.translations[frame, index])
            tvalues.append((rest + delta).tolist())
            # Absolute native local rotation includes the source/native frame relationship.
            rvalues.append(quaternion(qmul(qmul(parent_inverse, motion.rotations[frame, index]), frames[index])).tolist())
        times = [float(x) for x in motion.times]
        tracks.append(dict(schema_version=1, target=bone_id, path='translation', interpolation='LINEAR', times=times, values=tvalues))
        tracks.append(dict(schema_version=1, target=bone_id, path='rotation', interpolation='LINEAR', times=times, values=rvalues))
    clip = dict(schema_version=1, kind='hatch-3d-animation', id='bvh-motion', version='1.0.0',
                rig_id=rig_id, skeleton_version=skeleton_version, duration=duration, fps=nominal_fps,
                loop=False, tracks=tracks, events=[], contacts=[], root_motion='embedded', interruptible=True,
                reduced_motion_pose='neutral', provenance=dict(schema_version=1, tool_version='1.0.0',
                operation='decoded-bvh-to-native-clip', created_at='1970-01-01T00:00:00Z', input_hashes={}, ancestry=[]))
    # Keep private layout values out of the public skeleton contract.
    layout = dict(joints=[dict(name=j.name, parent=j.parent, offset=list(j.offset), channels=list(j.channels),
                               end_sites=[list(x) for x in j.end_sites], frame=frames[i].tolist())
                          for i, j in enumerate(motion.joints)], frame_time=float(motion.frame_time),
                  times=[float(x) for x in motion.times], ids=ids)
    validate_skeleton(skeleton)
    validate_contract(clip, 'AnimationClip')
    return BvhNativeClip(skeleton, clip, {ids[i]: motion.joints[i].name for i in range(count)}, layout)


def native_to_bvh(bridge, clip=None, skeleton=None) -> BvhMotion:
    """Recover BVH motion only when the native clip retains its source layout."""
    require(isinstance(bridge, BvhNativeClip), 'BVH_CLIP_METADATA',
            'Inverse conversion requires the retained BVH source layout metadata.')
    clip = bridge.clip if clip is None else clip
    skeleton = bridge.skeleton if skeleton is None else skeleton
    layout = bridge.source_layout
    require(isinstance(layout, dict) and layout.get('ids') and len(layout.get('joints', ())) == len(layout['ids']),
            'BVH_CLIP_METADATA', 'Retained BVH source layout is missing or invalid.')
    validate_contract(clip, 'AnimationClip')
    validate_skeleton(skeleton)
    require(clip['rig_id'] == bridge.clip['rig_id'] and clip['skeleton_version'] == skeleton['version'],
            'BVH_CLIP_METADATA', 'Clip and retained skeleton metadata do not match.')
    by_key = {(t['target'], t['path']): t for t in clip['tracks']}
    count = len(layout['ids']); times = np.asarray(layout['times'], dtype=float)
    translations = np.zeros((len(times), count, 3)); rotations = np.zeros((len(times), count, 4))
    for i, bone_id in enumerate(layout['ids']):
        translation = by_key.get((bone_id, 'translation'))
        rotation = by_key.get((bone_id, 'rotation'))
        require(translation is not None and rotation is not None and np.array_equal(translation['times'], layout['times'])
                and np.array_equal(rotation['times'], layout['times']), 'BVH_CLIP_METADATA',
                'Every source joint needs matching translation and rotation samples.')
        scale = by_key.get((bone_id, 'scale'))
        if scale is not None:
            values = np.asarray(scale['values'], dtype=float)
            require(np.allclose(values, [1., 1., 1.], atol=1e-8, rtol=0), 'BVH_CLIP_SCALE',
                    'Changing scale cannot be represented in BVH motion.')
        parent = layout['joints'][i]['parent']
        parent_inverse = IDENTITY_Q if parent is None else qinverse(layout['joints'][parent]['frame'])
        rest = np.asarray(skeleton['bones'][i]['rest']['translation'], dtype=float)
        for f in range(len(times)):
            translations[f, i] = qmatrix(quaternion(layout['joints'][parent]['frame'] if parent is not None else IDENTITY_Q)) @ (np.asarray(translation['values'][f]) - rest)
            rotations[f, i] = quaternion(qmul(qmul(layout['joints'][parent]['frame'] if parent is not None else IDENTITY_Q,
                                                    rotation['values'][f]), qinverse(layout['joints'][i]['frame'])))
    from rig_bvh import Joint
    joints = tuple(Joint(item['name'], item['parent'], tuple(item['offset']), tuple(item['channels']),
                         tuple(tuple(x) for x in item['end_sites'])) for item in layout['joints'])
    return BvhMotion(joints, float(layout['frame_time']), times.copy(), translations, rotations)
