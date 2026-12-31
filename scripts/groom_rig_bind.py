"""Compute portable hair-card skin influences from an explicit polyline."""
from __future__ import annotations

import numpy as np
from copy import deepcopy

from rig_contracts import merge_limits
from rig_math import bone_matrix, decompose
from rig_models import Mesh, SkinWeights
from rig_skeleton import evaluate_fk, validate_skeleton
from rig_skinning import validate_skin


def guide_skin_influences(guide, head_joint, chain_joints, vertex_locations):
    """Return (joint IDs, indices, weights) for a single card and its guide.

    ``guide`` is an ordered array of 3D points. Each vertex location is a
    (zero-based segment index, fraction) pair, with fraction in [0, 1]. This
    representation associates card rows with the guide without projecting wide
    or bent cards onto an ambiguous nearest segment. Repeated locations are
    allowed. Zero-length segments are rejected.

    The head is at arc-length zero. The supplied chain joints are assumed to
    occupy equally spaced arc-length stations ending at the guide tip; their
    IDs must already exist in the caller's skeleton. Adjacent stations blend
    with smoothstep. The result has four columns suitable for SkinWeights;
    the caller supplies the matching inverse bind matrices and mesh ID.
    """
    if not isinstance(head_joint, str) or not head_joint:
        raise ValueError('head joint must be a nonempty ID')
    if not isinstance(chain_joints, (list, tuple)) or not chain_joints:
        raise ValueError('at least one ordered chain joint is required')
    joints = [head_joint, *chain_joints]
    if (len(joints) > 65536 or any(not isinstance(j, str) or not j for j in joints)
            or len(set(joints)) != len(joints)):
        raise ValueError('joint IDs must be unique, nonempty strings, within the index limit')
    try:
        points = np.asarray(guide, dtype=np.float64)
        locations = np.asarray(vertex_locations, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('guide and vertex locations must be numeric arrays') from exc
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('guide must contain at least two finite 3D points')
    if locations.ndim != 2 or locations.shape[1] != 2 or not len(locations) or not np.isfinite(locations).all():
        raise ValueError('vertex locations must be a nonempty array of finite segment/fraction pairs')
    segments, fractions = locations[:, 0], locations[:, 1]
    if (np.any(segments < 0) or np.any(segments >= len(points) - 1)
            or np.any(segments != np.floor(segments))
            or np.any(fractions < 0) or np.any(fractions > 1)):
        raise ValueError('vertex locations must reference a guide segment and fraction in [0, 1]')
    with np.errstate(over='ignore', invalid='ignore'):
        delta = np.diff(points, axis=0)
        lengths = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if not np.isfinite(cumulative).all() or np.any(lengths <= 0) or np.any(np.diff(cumulative) <= 0):
        raise ValueError('guide segments must have positive, representable arc lengths')
    segment_indices = segments.astype(np.intp)
    distance = cumulative[segment_indices] + fractions * lengths[segment_indices]
    station = np.clip(distance / cumulative[-1] * len(chain_joints), 0, len(chain_joints))
    lower = np.minimum(np.floor(station).astype(np.intp), len(chain_joints) - 1)
    t = np.clip(station - lower, 0, 1)
    blend = t * t * (3 - 2 * t)
    indices = np.zeros((len(locations), 4), dtype=np.uint16)
    weights = np.zeros((len(locations), 4), dtype=np.float64)
    indices[:, 0], indices[:, 1] = lower, lower + 1
    weights[:, 0], weights[:, 1] = 1 - blend, blend
    return joints, indices, weights


def bind_guide(skeleton, head_id, mesh, guide, vertex_locations, child_joint_ids, *, limits=None):
    """Add an evenly spaced guide chain below ``head_id`` and bind one card.

    Guide and mesh positions are in canonical world space. The caller owns the
    explicit child IDs, which are rejected if any already exists in the rig.
    The input skeleton is never modified.
    """
    limits = merge_limits(limits)
    validate_skeleton(skeleton, limits)
    if not isinstance(mesh, Mesh):
        raise ValueError('mesh must be a native Mesh')
    if not isinstance(head_id, str) or head_id not in {b['id'] for b in skeleton['bones']}:
        raise ValueError('head ID must identify a bone in the skeleton')
    if not isinstance(child_joint_ids, (list, tuple)) or not child_joint_ids:
        raise ValueError('at least one child joint ID is required')
    existing = {b['id'] for b in skeleton['bones']}
    if any(not isinstance(j, str) or not j for j in child_joint_ids) or len(set(child_joint_ids)) != len(child_joint_ids):
        raise ValueError('child joint IDs must be unique nonempty strings')
    if existing.intersection(child_joint_ids):
        raise ValueError('child joint ID already exists in the skeleton')
    if len(skeleton['bones']) + len(child_joint_ids) > limits['bones']:
        raise ValueError('bone budget exceeded')

    points = np.asarray(guide, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('guide must contain at least two finite 3D points')
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    if not np.isfinite(cumulative).all() or np.any(lengths <= 0) or cumulative[-1] <= 0:
        raise ValueError('guide segments must have positive finite lengths')
    stations = np.linspace(0., cumulative[-1], len(child_joint_ids) + 1)[1:]
    heads = []
    for distance in stations:
        i = min(int(np.searchsorted(cumulative, distance, side='right') - 1), len(lengths)-1)
        heads.append(points[i] + delta[i] * ((distance-cumulative[i]) / lengths[i]))
    heads = np.asarray(heads)
    tails = np.vstack((heads[1:], points[-1]))
    # Skeleton bones need distinct head/tail positions. The final child joint
    # sits at the guide tip, so continue its display/deform axis by one station
    # interval along the guide's terminal tangent.
    interval = cumulative[-1] / len(child_joint_ids)
    tails[-1] = points[-1] + delta[-1] / lengths[-1] * interval

    result = deepcopy(skeleton)
    worlds = evaluate_fk(result)
    parent_id = head_id
    additions = []
    for name, head, tail in zip(child_joint_ids, heads, tails):
        world_matrix = bone_matrix(head, tail)
        parent_world = worlds[parent_id]
        local = np.linalg.inv(parent_world) @ world_matrix
        length = float(np.linalg.norm(tail-head))
        bone = dict(schema_version=1, id=name, role='hair', parent=parent_id,
                    rest=decompose(local), head=head.tolist(), tail=tail.tolist(), length=length,
                    roll=0., deform=True, mirror=None,
                    evidence=dict(source='procedural-fixture', reference='Explicit hair guide', confidence=1.))
        additions.append(bone)
        worlds[name] = world_matrix
        parent_id = name
    result['bones'].extend(additions)
    validate_skeleton(result, limits)
    joints, indices, weights = guide_skin_influences(guide, head_id, list(child_joint_ids), vertex_locations)
    rest = evaluate_fk(result)
    skin = SkinWeights(mesh.id, joints, indices, weights,
                       np.asarray([np.linalg.inv(rest[j]) for j in joints]))
    validate_skin(skin, mesh, result, limits)
    return result, skin
