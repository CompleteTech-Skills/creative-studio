"""Numerical review of adjacent evaluated Camera3D cuts.

This reports projection continuity only; it does not reframe, storyboard,
render transitions, or approve a cut visually.
"""
from __future__ import annotations

import math


def _vector(value, label):
    import numpy as np
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{label} must be a finite 3-vector')
    return result


def _sample(sample):
    import numpy as np
    from camera3d_math import _matrix
    if not isinstance(sample, dict) or not {'shot_id', 'world_matrix', 'projection_matrix', 'render'} <= set(sample):
        raise ValueError('evaluated samples require shot_id, world_matrix, projection_matrix and render')
    if not isinstance(sample['shot_id'], str) or not sample['shot_id']:
        raise ValueError('shot_id must be a non-empty string')
    world = _matrix(sample['world_matrix'], rigid=True)
    projection = _matrix(sample['projection_matrix'])
    render = sample['render']
    if not isinstance(render, dict):
        raise ValueError('render settings must be a Camera3D render document')
    width, height = render.get('width'), render.get('height')
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n)
           or n < 1 or int(n) != n for n in (width, height)):
        raise ValueError('render width and height must be positive integer pixel dimensions')
    if abs(float(np.linalg.det(projection))) < 1e-12:
        raise ValueError('evaluated projection_matrix must be invertible')
    return world, projection, int(width), int(height)


def _project(point, camera):
    import numpy as np
    world, projection, width, height = camera
    camera_point = np.linalg.inv(world) @ np.r_[point, 1.]
    clip = projection @ camera_point
    if camera_point[2] >= -1e-10 or abs(float(clip[3])) < 1e-12:
        return None
    ndc = clip[:3] / clip[3]
    if not np.isfinite(ndc).all():
        return None
    pixel = [float((ndc[0] + 1) * width / 2), float((1 - ndc[1]) * height / 2)]
    # Projection diagonal gives local screen density. Perspective divides by
    # camera depth; orthographic projection has constant density.
    sx, sy = abs(float(projection[0, 0])) * width / 2, abs(float(projection[1, 1])) * height / 2
    if abs(float(projection[3, 2])) > 1e-12:
        sx /= -float(camera_point[2]); sy /= -float(camera_point[2])
    scale = math.sqrt(sx * sy)
    if not math.isfinite(scale) or scale <= 0:
        return None
    return {'pixel': pixel, 'scale_px_per_m': scale}


def _thresholds(thresholds):
    values = {'position_px': 10.0, 'scale_ratio': 1.5}
    if thresholds is not None:
        if not isinstance(thresholds, dict) or set(thresholds) - set(values):
            raise ValueError('thresholds accept position_px and scale_ratio')
        values.update(thresholds)
    for key, value in values.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (key == 'scale_ratio' and value < 1)):
            raise ValueError(f'invalid {key} threshold')
    return values


def review_adjacent_cuts(cuts, landmarks, action_axis, thresholds=None, intentional_cuts=()):
    """Review evaluated outgoing/incoming camera samples at each cut.

    Each camera sample has ``shot_id``, ``world_matrix``, the already evaluated
    ``projection_matrix``, and ``render`` (pixel dimensions). ``landmarks`` is
    a mapping of stable IDs to world-space XYZ points. ``action_axis`` has
    world-space ``origin`` and ordered ``direction``. Its side plane is spanned
    by that direction and canonical world +Y. ``intentional_cuts`` contains
    integer cut indices; measurements remain, findings are suppressed.
    """
    import numpy as np
    if not isinstance(cuts, (list, tuple)):
        raise ValueError('cuts must be an ordered sequence')
    if not isinstance(landmarks, dict):
        raise ValueError('landmarks must map IDs to world-space points')
    points = {name: _vector(point, f'landmark {name}') for name, point in landmarks.items()}
    if not isinstance(action_axis, dict) or set(action_axis) != {'origin', 'direction'}:
        raise ValueError('action_axis requires origin and direction')
    origin = _vector(action_axis['origin'], 'action axis origin')
    direction = _vector(action_axis['direction'], 'action axis direction')
    length = float(np.linalg.norm(direction))
    if length < 1e-10:
        raise ValueError('action axis direction must be nonzero')
    direction /= length
    side_normal = np.cross(direction, [0., 1., 0.])
    side_length = float(np.linalg.norm(side_normal))
    if side_length >= 1e-10:
        side_normal /= side_length
    limits = _thresholds(thresholds)
    intentional = set(intentional_cuts)
    if any(isinstance(i, bool) or not isinstance(i, int) for i in intentional):
        raise ValueError('intentional_cuts must contain integer cut indices')
    if any(i < 0 or i >= len(cuts) for i in intentional):
        raise ValueError('intentional cut index is outside cuts')
    reports = []
    for index, cut in enumerate(cuts):
        if not isinstance(cut, dict) or not {'outgoing', 'incoming'} <= set(cut):
            raise ValueError('each cut requires outgoing and incoming camera samples')
        outgoing, incoming = cut['outgoing'], cut['incoming']
        oc, ic = _sample(outgoing), _sample(incoming)
        out_side = in_side = None
        if side_length >= 1e-10:
            out_side = float(np.dot(oc[0][:3, 3] - origin, side_normal))
            in_side = float(np.dot(ic[0][:3, 3] - origin, side_normal))
        details, findings = {}, []
        axis_indeterminate = (side_normal is None or out_side is None or in_side is None
                              or abs(out_side) <= 1e-9 or abs(in_side) <= 1e-9)
        crossing = not axis_indeterminate and out_side * in_side < 0
        if axis_indeterminate:
            cut_axis = {'status': 'indeterminate',
                        'reason': 'camera lies on or axis has no defined side plane'}
        else:
            cut_axis = {'status': 'measured', 'outgoing_signed_distance_m': out_side,
                        'incoming_signed_distance_m': in_side, 'crossed': crossing}
        if crossing:
            findings.append({'type': 'action_axis_crossing',
                             'from_shot_id': outgoing['shot_id'],
                             'to_shot_id': incoming['shot_id']})
        for name, point in points.items():
            a, b = _project(point, oc), _project(point, ic)
            if a is None or b is None:
                details[name] = {'status': 'indeterminate', 'reason': 'landmark is behind or unprojectable by a camera'}
                continue
            dx, dy = b['pixel'][0] - a['pixel'][0], b['pixel'][1] - a['pixel'][1]
            position_change = math.hypot(dx, dy)
            ratio = max(a['scale_px_per_m'], b['scale_px_per_m']) / min(a['scale_px_per_m'], b['scale_px_per_m'])
            sides = ['left' if a['pixel'][0] < oc[2] / 2 else 'right',
                     'left' if b['pixel'][0] < ic[2] / 2 else 'right']
            axis_result = dict(cut_axis)
            details[name] = {'status': 'measured', 'outgoing_pixel': a['pixel'], 'incoming_pixel': b['pixel'],
                             'position_delta_px': [dx, dy], 'position_change_px': position_change,
                             'outgoing_scale_px_per_m': a['scale_px_per_m'],
                             'incoming_scale_px_per_m': b['scale_px_per_m'], 'scale_ratio': ratio,
                             'screen_side': sides, 'action_axis': axis_result}
            if position_change > limits['position_px']:
                findings.append({'landmark_id': name, 'type': 'position_change', 'value': position_change})
            if ratio > limits['scale_ratio']:
                findings.append({'landmark_id': name, 'type': 'scale_change', 'value': ratio})
            if sides[0] != sides[1]:
                findings.append({'landmark_id': name, 'type': 'screen_side_change', 'from': sides[0], 'to': sides[1]})
        if index in intentional:
            findings = []
        reports.append({'cut_index': index, 'outgoing_shot_id': outgoing['shot_id'],
                        'incoming_shot_id': incoming['shot_id'], 'intentional': index in intentional,
                        'action_axis': cut_axis, 'landmarks': details, 'findings': findings})
    return {'cuts': reports}
