"""Solve perspective dolly-zoom samples against the Camera3D optical gate.

Positive travel moves forward along camera-local -Z. Subject depth is measured
from the initial camera position along that optical axis. Each accepted sample
keeps the subject plane's projected height constant while changing parallax.
The input documents and transform are never modified.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real


def _finite_number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'dolly zoom {name} must be finite')
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f'dolly zoom {name} must be positive')
    return value


def solve_dolly_zoom(optics, render, world_matrix, subject_depth_m, travel_samples_m,
                     *, lens_limits_mm=None):
    """Return solved camera samples and diagnostics for a constant-size subject.

    `optics` and `render` are validated Camera3D documents. `world_matrix` is a
    rigid camera world transform in canonical coordinates. `travel_samples_m`
    contains signed offsets along local -Z, with positive values moving toward
    the subject. Lens limits, when supplied, are inclusive `(min_mm, max_mm)`.
    Samples that cross clipping or lens limits are retained with diagnostics but
    have no usable `world_matrix`/`optics` result.
    """
    from camera3d_contracts import validate
    from camera3d_math import optical_gate, _matrix

    validate(optics, 'optics')
    validate(render, 'render')
    if optics['projection']['type'] != 'perspective':
        raise ValueError('dolly zoom requires perspective optics; orthographic projection is unsupported')
    depth = _finite_number(subject_depth_m, 'subject depth', positive=True)
    if not isinstance(travel_samples_m, (list, tuple)) or not 1 <= len(travel_samples_m) <= 4096:
        raise ValueError('dolly zoom travel samples must be a nonempty bounded sequence')
    travels = [_finite_number(value, 'travel sample') for value in travel_samples_m]
    matrix = _matrix(world_matrix, rigid=True).copy()
    projection = optics['projection']
    focal0 = float(projection['focal_length_mm'])
    near, far = float(projection['near_clip_m']), float(projection['far_clip_m'])
    gate_width, gate_height = optical_gate(optics, render)
    if lens_limits_mm is not None:
        if not isinstance(lens_limits_mm, (list, tuple)) or len(lens_limits_mm) != 2:
            raise ValueError('dolly zoom lens limits must be a (minimum, maximum) pair')
        lens_min = _finite_number(lens_limits_mm[0], 'minimum lens limit', positive=True)
        lens_max = _finite_number(lens_limits_mm[1], 'maximum lens limit', positive=True)
        if lens_min > lens_max:
            raise ValueError('dolly zoom lens limits are reversed')
    else:
        lens_min = lens_max = None

    initial_size_factor = focal0 / depth
    forward = -matrix[:3, 2]
    samples = []
    for travel in travels:
        distance = depth - travel
        diagnostics = []
        if distance <= 0:
            diagnostics.append('subject is at or behind the camera')
        elif distance < near:
            diagnostics.append('subject crosses near clipping limit')
        elif distance > far:
            diagnostics.append('subject crosses far clipping limit')
        focal = focal0 * distance / depth
        if lens_min is not None and not lens_min <= focal <= lens_max:
            diagnostics.append(f'required focal length {focal:.12g} mm is outside requested lens limits')
        record = {'travel_m': travel, 'subject_distance_m': distance,
                  'focal_length_mm': focal, 'accepted': not diagnostics,
                  'diagnostics': diagnostics}
        if not diagnostics:
            moved = matrix.copy()
            moved[:3, 3] += forward * travel
            solved_optics = deepcopy(optics)
            solved_optics['projection']['focal_length_mm'] = focal
            validate(solved_optics, 'optics')
            record.update(world_matrix=moved.tolist(), optics=solved_optics,
                          gate_mm=[gate_width, gate_height],
                          apparent_size_factor=initial_size_factor)
        samples.append(record)
    return {'samples': samples, 'accepted': all(sample['accepted'] for sample in samples),
            'diagnostics': [message for sample in samples for message in sample['diagnostics']]}
