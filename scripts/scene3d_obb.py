"""Oriented box queries for evaluated Scene3D node bounds.

Bounds are derived from each node's own local bounds and exact evaluated world
matrix. Queries use a conservative world AABB broad phase followed by the full
15-axis separating-axis test. Distances and ``tolerance_m`` are in canonical
world meters.
"""
from __future__ import annotations

import numpy as np


def _finite_scalar(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(label + ' must be finite.')
    return float(value)


def oriented_box(graph, node_id):
    """Return a node's world OBB, rejecting transforms that introduce shear."""
    evaluated = graph.evaluate_base(node_id, aggregate_bounds=False)
    nodes = graph._nodes()
    node = nodes[node_id]
    bounds = node['bounds']
    if bounds is None and 'asset' in node:
        bounds = graph._asset_bounds.get(node['asset']['id'] + '@' + node['asset']['version'])
    if bounds is None:
        raise ValueError('Node has no local bounds.')
    lower = np.asarray(bounds['minimum'], dtype=np.float64)
    upper = np.asarray(bounds['maximum'], dtype=np.float64)
    world = np.asarray(evaluated['world_matrix'], dtype=np.float64)
    linear = world[:3, :3]
    lengths = np.linalg.norm(linear, axis=0)
    if not np.isfinite(lengths).all() or np.any(lengths <= np.finfo(float).tiny):
        raise ValueError('World transform is singular and cannot represent an oriented box.')
    axes = (linear / lengths).T
    # A local rectangular box remains an OBB exactly when its transformed edge
    # directions are mutually perpendicular. Reflections are valid: axis signs
    # are retained in ``axes`` and lengths remain positive.
    gram = axes @ axes.T
    if not np.allclose(gram, np.eye(3), atol=1e-9, rtol=1e-9):
        raise ValueError('World transform contains shear; an oriented box cannot represent it.')
    local_center = (lower + upper) * 0.5
    half = (upper - lower) * 0.5
    center = linear @ local_center + world[:3, 3]
    extents = half * lengths
    if not np.isfinite(center).all() or not np.isfinite(extents).all():
        raise ValueError('World bounds overflow.')
    return {'center': center.tolist(), 'axes': axes.tolist(),
            'half_extents': extents.tolist()}


def _radius(box, axis):
    axes = np.asarray(box['axes'])
    half = np.asarray(box['half_extents'])
    return float(np.dot(half, np.abs(axes @ axis)))


def _aabb(box):
    axes = np.asarray(box['axes'])
    half = np.asarray(box['half_extents'])
    center = np.asarray(box['center'])
    extent = np.abs(axes.T) @ half
    return center - extent, center + extent


def overlap(graph, first_id, second_id, *, tolerance_m=0.0):
    """Test two node boxes and return overlap or a separating/contact detail.

    A gap no larger than ``tolerance_m`` is treated as contact. The separation
    direction points from the first argument's node toward the second's.
    """
    tolerance = _finite_scalar(tolerance_m, 'tolerance_m')
    if tolerance < 0:
        raise ValueError('tolerance_m must be nonnegative.')
    if first_id == second_id:
        raise ValueError('Overlap query requires two distinct nodes.')
    first, second = oriented_box(graph, first_id), oriented_box(graph, second_id)
    ids = tuple(sorted((first_id, second_id)))
    # Use center differences for all narrow-phase projections. This avoids
    # subtracting large absolute world projections at distant scene origins.
    delta = np.asarray(second['center'], dtype=np.float64) - np.asarray(first['center'], dtype=np.float64)
    axes_a, axes_b = np.asarray(first['axes']), np.asarray(second['axes'])
    aa, ab = _aabb(first), _aabb(second)
    if np.any(aa[1] + tolerance < ab[0]) or np.any(ab[1] + tolerance < aa[0]):
        axis_index = int(np.argmax(np.maximum(ab[0] - aa[1], aa[0] - ab[1])))
        direction = np.zeros(3)
        direction[axis_index] = 1.0 if delta[axis_index] >= 0 else -1.0
        return {'overlaps': False, 'separating_direction': direction.tolist(),
                'contact': None, 'node_ids': ids}

    candidates = [*axes_a, *axes_b]
    candidates.extend(np.cross(a, b) for a in axes_a for b in axes_b)
    best_overlap = float('inf')
    best_axis = None
    for candidate in candidates:
        length = float(np.linalg.norm(candidate))
        if length <= 1e-12:
            continue
        axis = candidate / length
        signed = float(np.dot(delta, axis))
        penetration = _radius(first, axis) + _radius(second, axis) - abs(signed)
        if penetration < -tolerance:
            oriented = axis if signed >= 0 else -axis
            return {'overlaps': False, 'separating_direction': oriented.tolist(),
                    'contact': None, 'node_ids': ids}
        if penetration < best_overlap:
            best_overlap, best_axis = penetration, (axis if signed >= 0 else -axis)
    if best_axis is None:  # Defensive: orthonormal OBBs always provide face axes.
        raise ValueError('Could not construct a separating axis for the boxes.')
    return {'overlaps': True, 'separating_direction': None,
            'contact': {'depth_m': max(0.0, float(best_overlap)),
                        'direction': best_axis.tolist()},
            'node_ids': ids}
