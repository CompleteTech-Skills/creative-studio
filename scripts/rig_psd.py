"""Evaluate explicitly supplied joint-driven corrective morphs on a solved pose.

Call after bone solving and before deformation. Bindings are dictionaries with
``bone``, ``target`` (exact ``mesh::morph``), ``min_rad``, ``max_rad``, and
optional ``axis``. Without an axis the measure is shortest quaternion angular
distance from local rest; with one it is signed twist in the bone's rest-local
frame, in [-pi, pi). The ramp produces an absolute morph weight in [0, 1].
Owned targets must not already appear in the pose or in gaze eyelid bindings.
The caller owns scheduling; bindings are not persisted or installed as drivers.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from rig_errors import RigError, require
from rig_math import qangle, quaternion, signed_twist, unit, vector
from rig_skeleton import evaluate_fk


def _local_twist(rest, posed, axis):
    # Keep the terms of conjugate(rest) * posed so cancellation inside
    # each component contributes to the half-turn error bounds.
    x, y, z, w = rest
    a, b, c, d = posed
    terms = ((w*a, -x*d, -y*c, z*b),
             (w*b, x*c, -y*d, -z*a),
             (w*c, -x*b, y*a, -z*d),
             (w*d, x*a, y*b, z*c))
    relative = [math.fsum(row) for row in terms]
    tolerance = 4 * math.ulp(1.)

    # A tiny scalar such as cos(pi/2) can amplify projection roundoff.
    # Weight each component's original products by its axis contribution
    # so a tiny isolated term is still distinguishable from zero.
    projection = math.fsum(relative[i] * axis[i] for i in range(3))
    scale = math.fsum(abs(axis[i] * term) for i in range(3) for term in terms[i])
    if abs(projection) <= tolerance * scale:
        return 0.
    if abs(relative[3]) <= tolerance * math.fsum(map(abs, terms[3])):
        return -math.pi  # Either sign of a nonzero projection gives -pi.
    return signed_twist(relative, axis)


def evaluate_correctives(rig, pose: dict, corrective_morphs: list[dict]) -> dict:
    """Return an independent pose with validated corrective weights applied."""
    require(isinstance(pose, dict) and isinstance(pose.get('bones'), dict)
            and isinstance(pose.get('morphs'), dict), 'RIG_PSD_POSE',
            'Correctives require a native solved pose with bones and morphs.')
    require(isinstance(corrective_morphs, (list, tuple)), 'RIG_PSD_BINDING',
            'Corrective bindings must be a sequence.')
    evaluate_fk(rig.skeleton, pose)  # Also checks the hierarchy and pose references.
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    meshes = rig.geometry.by_id()
    gaze = rig.manifest.get('facial', {}).get('eyelids', [])
    owned = {(entry.get('mesh'), entry.get('morph')) for entry in gaze}
    targets = set()
    prepared = []
    for binding in corrective_morphs:
        require(isinstance(binding, dict) and set(binding) <= {'bone', 'target', 'min_rad', 'max_rad', 'axis'}
                and {'bone', 'target', 'min_rad', 'max_rad'} <= set(binding),
                'RIG_PSD_BINDING', 'A corrective needs a bone, target and activation ramp.')
        bone_id, target = binding['bone'], binding['target']
        require(isinstance(bone_id, str) and bone_id in bones, 'RIG_PSD_BONE',
                'Corrective bone must exist in the skeleton.')
        require(isinstance(target, str) and target.count('::') == 1, 'RIG_PSD_TARGET',
                'Corrective target must be an explicit mesh::morph.')
        mesh_id, morph = target.split('::')
        require(mesh_id in meshes and morph in meshes[mesh_id].morphs, 'RIG_PSD_TARGET',
                'Corrective target must reference an existing mesh morph.', asset=target)
        key = (mesh_id, morph)
        weights = pose['morphs'].get(mesh_id, {})
        require(isinstance(weights, dict), 'RIG_PSD_POSE', 'Morph weights must be a mapping.')
        require(key not in targets and key not in owned and morph not in weights,
                'RIG_PSD_CONFLICT', 'Corrective target has competing bindings or pose weights.', asset=target)
        targets.add(key)
        low, high = binding['min_rad'], binding['max_rad']
        try:
            valid_range = (type(low) in (int, float) and type(high) in (int, float)
                           and math.isfinite(low) and math.isfinite(high) and low < high)
        except OverflowError:
            valid_range = False
        require(valid_range, 'RIG_PSD_RANGE', 'Activation ramp must have finite increasing endpoints.')
        try:
            axis = None
            if 'axis' in binding:
                direction = vector(binding['axis'])
                # Prevent overflow in unit's squared norm without rescaling tiny axes.
                scale = np.max(np.abs(direction))
                axis = unit(direction / scale if scale > 1 else direction)
        except (TypeError, ValueError, OverflowError) as exc:
            if isinstance(exc, RigError):
                raise
            raise RigError('RIG_PSD_AXIS', 'Axis must be a finite nonzero 3-vector.') from exc
        bone = bones[bone_id]
        rest = quaternion(bone['rest']['rotation'], strict=True)
        override = pose['bones'].get(bone_id, {})
        posed = rest
        if 'rotation' in override:
            rotation = override['rotation']
            # Normalizing an already normalized rest can change its last bits.
            if not (np.array_equal(rotation, rest) or np.array_equal(rotation, -rest)):
                posed = quaternion(rotation, strict=True)
        if (posed == rest).all() or (posed == -rest).all():
            # Exact rest rotations must not acquire twist through roundoff.
            angle = 0.
        elif axis is None:
            angle = qangle(rest, posed)
        else:
            angle = _local_twist(rest, posed, axis)
        if angle <= low:
            weight = 0.
        elif angle >= high:
            weight = 1.
        else:
            try:
                span = float(high - low)
            except OverflowError:
                # Integer subtraction can produce a span too large for a float.
                span = math.inf
            # Halve only when subtraction overflows, preserving tiny ramps.
            weight = ((angle - low) / span if math.isfinite(span) else
                      (angle / 2 - low / 2) / (high / 2 - low / 2))
        prepared.append((mesh_id, morph, weight))
    result = deepcopy(pose)
    result['morphs'] = result['morphs'].copy()
    for mesh_id, morph, weight in prepared:
        weights = result['morphs'].get(mesh_id, {}).copy()
        weights[morph] = weight
        result['morphs'][mesh_id] = weights
    return result
