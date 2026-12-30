"""Grid snapping for SceneGraph transforms.

Translation and scale use scene units (meters). Rotation steps use degrees.
Exact half steps round away from zero, including negative coordinates.
"""
from __future__ import annotations

import math
import numpy as np

from rig_math import axis_angle, qmul, quaternion
from scene3d_graph import SceneGraph, transform_for_matrix
from scene3d_math import local_matrix


def _vec(value, label, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{label} must be a finite scalar or three-vector.')
    try:
        raw = np.asarray(value)
        if raw.dtype.kind == 'b':
            raise ValueError(f'{label} must be a finite scalar or three-vector.')
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must be a finite scalar or three-vector.') from exc
    if a.ndim == 0:
        a = np.repeat(a, 3)
    if a.shape != (3,) or not np.isfinite(a).all() or (positive and np.any(a <= 0)):
        raise ValueError(f'{label} must be a finite scalar or three-vector' + (' with positive values.' if positive else '.'))
    return a


def _round(value):
    return np.copysign(np.floor(np.abs(value) + .5), value)


def preview_snap(graph: SceneGraph, node_id: str, *, operation, step, space='local',
                 origin=(0, 0, 0), axis='z'):
    """Calculate one translation, rotation or scale snap without changing graph."""
    if not isinstance(graph, SceneGraph):
        raise TypeError('graph must be a SceneGraph.')
    if operation not in ('translation', 'rotation', 'scale'):
        raise ValueError("operation must be 'translation', 'rotation' or 'scale'.")
    if space not in ('local', 'world'):
        raise ValueError("space must be 'local' or 'world'.")
    if axis not in ('x', 'y', 'z'):
        raise ValueError("axis must be 'x', 'y' or 'z'.")
    node = graph._editable(node_id)
    value = graph.transform(node_id, space=space)
    transform = (transform_for_matrix(np.asarray(value), pivot=node['transform'].get('pivot'))
                 if space == 'world' else dict(value))

    if operation == 'translation':
        spacing = _vec(step, 'step', positive=True)
        zero = _vec(origin, 'origin')
        if space == 'world':
            matrix = np.asarray(value, dtype=float)
            position = matrix[:3, 3]
            snapped = zero + _round((position - zero) / spacing) * spacing
            pivot = np.asarray(transform.get('pivot', [0, 0, 0]), dtype=float)
            transform['translation'] = (snapped - pivot + matrix[:3, :3] @ pivot).tolist()
        else:
            position = np.asarray(transform['translation'], dtype=float)
            transform['translation'] = (zero + _round((position - zero) / spacing) * spacing).tolist()
    elif operation == 'rotation':
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0:
            raise ValueError('rotation step must be finite and positive degrees.')
        idx = {'x': 0, 'y': 1, 'z': 2}[axis]
        q = quaternion(transform['rotation'])
        angle = 2 * math.atan2(float(q[idx]), float(q[3]))
        angle = float(_round(np.asarray(angle / math.radians(step)))) * math.radians(step)
        # Replace the selected axis-angle contribution while preserving the
        # remaining quaternion components through a relative axis rotation.
        original_angle = 2 * math.atan2(float(q[idx]), float(q[3]))
        delta = axis_angle(np.eye(3)[idx], angle - original_angle)
        transform['rotation'] = (qmul(delta, q) if space == 'world' else qmul(q, delta)).tolist()
    else:
        spacing = _vec(step, 'step', positive=True)
        scale = np.asarray(transform['scale'], dtype=float)
        snapped = _round(scale / spacing) * spacing
        if np.any(snapped <= 0):
            raise ValueError('Snapped scale must remain positive.')
        transform['scale'] = snapped.tolist()

    candidate = local_matrix(transform).tolist() if space == 'world' else transform
    return {'identifier': node_id, 'space': space, 'revision': graph.revision,
            'transform': candidate}


def apply_snap(graph: SceneGraph, preview):
    """Apply a preview only against the revision it was computed from."""
    if not isinstance(graph, SceneGraph):
        raise TypeError('graph must be a SceneGraph.')
    if not isinstance(preview, dict) or set(preview) != {'identifier', 'space', 'revision', 'transform'}:
        raise ValueError('Invalid snap preview.')
    if type(preview['revision']) is not int:
        raise ValueError('Preview revision must be an integer.')
    return graph.set_transform(preview['identifier'], preview['transform'], space=preview['space'],
                               expected_revision=preview['revision'])
