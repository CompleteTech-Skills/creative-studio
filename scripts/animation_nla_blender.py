"""Export standalone sampled NLA actions as named glTF animations.

This adapter accepts evaluated poses only. It does not inspect Blender or
interpret strip documents; callers provide the sample times and pose values.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real
import os
from pathlib import Path
import tempfile

import numpy as np

from rig_animation import clip_from_poses
from rig_errors import RigError, require
from rig_gltf import export_gltf
from rig_models import RigAsset


def _validate_samples(rig: RigAsset, name: str, times, poses) -> None:
    require(isinstance(name, str) and bool(name.strip()), 'RIG_NLA_NAME',
            'Sampled action names must be nonempty strings.')
    require(isinstance(times, (list, tuple)) and isinstance(poses, (list, tuple))
            and len(times) == len(poses) and len(times) >= 2,
            'RIG_NLA_SAMPLES', 'Each action needs matching times and at least two poses.')
    try:
        converted = [float(value) for value in times]
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('RIG_NLA_TIME', 'Sample times must be numeric.') from exc
    require(all(math.isfinite(value) for value in converted) and converted[0] == 0
            and all(a < b for a, b in zip(converted, converted[1:])),
            'RIG_NLA_TIME', 'Sample times must be finite, increasing, and begin at zero.')
    # glTF animation input accessors are float32. Reject keys that collapse
    # after conversion, including the terminal key.
    packed = np.asarray(converted, dtype=np.float32)
    require(np.isfinite(packed).all() and np.all(np.diff(packed.astype(np.float64)) > 0),
            'RIG_NLA_TIME_PRECISION', 'Sample times collapse at glTF float32 precision.')
    known = {bone['id'] for bone in rig.skeleton['bones']}
    meshes = rig.geometry.by_id()
    require(all(isinstance(pose, dict) and isinstance(pose.get('bones', {}), dict) for pose in poses),
            'RIG_NLA_POSE', 'Every sample must be a pose object with a bones mapping.')
    for pose in poses:
        morphs = pose.get('morphs', {})
        require(isinstance(morphs, dict), 'RIG_NLA_POSE',
                'Sample morphs must be a mapping of mesh IDs to weights.')
        for mesh_id, weights in morphs.items():
            require(mesh_id in meshes and isinstance(weights, dict), 'RIG_NLA_POSE',
                    'Sample morphs must target known meshes with weight mappings.')
            require(set(weights) <= set(meshes[mesh_id].morphs), 'RIG_NLA_POSE',
                    'Sample morphs must target morphs declared by their mesh.')
            for value in weights.values():
                require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                        and -2 <= value <= 2 and math.isfinite(value), 'RIG_NLA_POSE',
                        'Sample morph weights must be finite numbers in [-2, 2].')
        require(set(pose.get('bones', {})) <= known, 'RIG_POSE_REFERENCE',
                'Sample pose targets a bone missing from the rig.')
        for values in pose.get('bones', {}).values():
            require(isinstance(values, dict) and set(values) <= {'translation', 'rotation', 'scale'},
                    'RIG_NLA_POSE', 'Bone samples may contain only local transform channels.')
            for path, value in values.items():
                try:
                    array = np.asarray(value, dtype=float)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RigError('RIG_NLA_POSE', 'Sample transform must contain numeric values.') from exc
                width = 4 if path == 'rotation' else 3
                require(array.shape == (width,) and np.isfinite(array).all(), 'RIG_NLA_POSE',
                        'Sample transform has invalid dimensions or nonfinite values.')


def export_sampled_actions(rig: RigAsset, destination: str | Path, actions: list[dict]) -> dict:
    """Export existing rig clips plus sampled standalone actions to a GLB.

    Each action has ``name``, ``times`` and ``poses`` keys. Poses use the
    rig's local translation, XYZW rotation and scale representation.
    """
    require(isinstance(actions, (list, tuple)) and actions, 'RIG_NLA_ACTIONS',
            'At least one sampled action is required.')
    names = [action.get('name') for action in actions if isinstance(action, dict)]
    require(len(names) == len(actions) and all(isinstance(name, str) for name in names),
            'RIG_NLA_NAME', 'Sampled action names must be strings.')
    require(len(set(names)) == len(names), 'RIG_NLA_DUPLICATE',
            'Sampled action names must be unique.')
    require(not (set(names) & set(rig.clips)), 'RIG_NLA_DUPLICATE',
            'Sampled action names cannot duplicate existing clips.')
    working = deepcopy(rig)
    for action in actions:
        _validate_samples(working, action['name'], action.get('times'), action.get('poses'))
        poses = deepcopy(action['poses'])
        for pose in poses:
            pose.setdefault('bones', {})
        clip = clip_from_poses(working, action['name'], list(action['times']), poses)
        working.clips[clip['id']] = clip

    destination = Path(destination)
    require(destination.suffix.lower() == '.glb', 'RIG_FORMAT', 'Sampled actions require a .glb destination.')
    require(not destination.exists(), 'RIG_OUTPUT_EXISTS', 'Refusing to overwrite an existing output.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.sampled-actions-', suffix='.glb', dir=destination.parent)
    os.close(descriptor)
    Path(temporary).unlink()
    try:
        receipt = export_gltf(working, temporary, bake=False)
        # A hard link publishes atomically and fails if another writer created
        # the destination after the initial check.
        os.link(temporary, destination)
        receipt['path'] = str(destination)
        return receipt
    finally:
        try:Path(temporary).unlink()
        except FileNotFoundError:pass
