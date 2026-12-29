"""Compute portable hair-card skin influences from an explicit polyline."""
from __future__ import annotations

import numpy as np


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
