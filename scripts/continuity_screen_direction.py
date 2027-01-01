"""Measure mapped-subject screen travel on both sides of a shot cut."""
from __future__ import annotations

from fractions import Fraction
import math

import camera3d_math


def _time(value):
    if not isinstance(value, dict) or set(value) != {'numerator', 'denominator'}:
        raise ValueError('time must be a numerator/denominator pair')
    n, d = value['numerator'], value['denominator']
    if type(n) is not int or type(d) is not int or d <= 0:
        raise ValueError('time must use integer values and a positive denominator')
    return Fraction(n, d)


def _digest(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(name + ' must be a lowercase SHA-256 digest')
    return value


def _inverse(matrix):
    import numpy as np
    return np.linalg.inv(camera3d_math._matrix(matrix, rigid=True))


def _read_sample(item):
    expected = {'time', 'fps', 'frame', 'world_anchor', 'camera_world_matrix',
                'projection_matrix', 'render_size', 'frame_hash', 'camera_hash'}
    if not isinstance(item, dict) or set(item) != expected:
        raise ValueError('sample has an invalid field set')
    time, fps = _time(item['time']), _time(item['fps'])
    if fps <= 0 or type(item['frame']) is not int or item['frame'] < 0:
        raise ValueError('sample fps must be positive and frame nonnegative')
    if not isinstance(item['render_size'], (list, tuple)) or len(item['render_size']) != 2:
        raise ValueError('render_size must contain width and height')
    width, height = item['render_size']
    camera3d_math._raster_size(width, height)
    camera3d_math.validate_evaluated_matrices({
        'world_matrix': item['camera_world_matrix'],
        'view_matrix': _inverse(item['camera_world_matrix']),
        'projection_matrix': item['projection_matrix']})
    projected = camera3d_math.project(item['world_anchor'], item['camera_world_matrix'],
                                      item['projection_matrix'], width, height)
    return {'time': time, 'fps': fps, 'frame': item['frame'],
            'pixel': projected['pixel'], 'depth_m': projected['depth_m'],
            'frame_hash': _digest(item['frame_hash'], 'frame_hash'),
            'camera_hash': _digest(item['camera_hash'], 'camera_hash')}


def _side(value):
    if not isinstance(value, dict) or set(value) != {'subject_id', 'samples'}:
        raise ValueError('side must contain subject_id and samples')
    if not isinstance(value['subject_id'], str) or not value['subject_id']:
        raise ValueError('subject_id must be nonempty')
    raw = value['samples']
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return value['subject_id'], None
    samples = sorted((_read_sample(s) for s in raw), key=lambda s: s['time'])
    if samples[0]['time'] == samples[1]['time']:
        return value['subject_id'], None
    return value['subject_id'], samples


def _scoped(subject, edges, changes):
    for change in changes:
        if not isinstance(change, dict) or set(change) != {'subject_id', 'scope'}:
            raise ValueError('intentional axis change has invalid fields')
        if change['subject_id'] != subject:
            continue
        scope = change['scope']
        if not isinstance(scope, dict) or set(scope) != {'start', 'end'}:
            raise ValueError('intentional axis scope needs start and end')
        start, end = _time(scope['start']), _time(scope['end'])
        if start < end and start <= edges[1] < end:
            return True
    return False


def _sample_evidence(samples):
    return [{'time': {'numerator': s['time'].numerator, 'denominator': s['time'].denominator},
             'frame': s['frame'],
             'fps': {'numerator': s['fps'].numerator, 'denominator': s['fps'].denominator},
             'camera_hash': s['camera_hash'], 'frame_hash': s['frame_hash']}
            for s in samples]


def analyze_cut(outgoing, incoming, *, tolerance_px=1.0, intentional_axis_changes=()):
    """Classify projected horizontal travel reversal across linked shot sides.

    Each sample is projected independently through its evaluated camera world and
    projection matrices, supporting moving cameras and unequal frame rates.
    """
    if isinstance(tolerance_px, bool) or not isinstance(tolerance_px, (int, float)) or not math.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError('tolerance_px must be finite and nonnegative')
    if not isinstance(intentional_axis_changes, (list, tuple)):
        raise ValueError('intentional_axis_changes must be a sequence')
    out_id, out = _side(outgoing)
    in_id, inc = _side(incoming)
    evidence = {'tolerance_px': float(tolerance_px)}
    if out is None or inc is None or out_id != in_id:
        evidence['subject_ids'] = [out_id, in_id]
        return {'status': 'insufficient_evidence', 'evidence': evidence}
    vectors = [samples[1]['pixel'][0] - samples[0]['pixel'][0] for samples in (out, inc)]
    evidence['subject_id'] = out_id
    evidence['outgoing'] = {'signed_screen_displacement_px': vectors[0], 'samples': _sample_evidence(out)}
    evidence['incoming'] = {'signed_screen_displacement_px': vectors[1], 'samples': _sample_evidence(inc)}
    if any(s['depth_m'] <= 0 for s in (*out, *inc)):
        return {'status': 'unprojectable', 'evidence': evidence}
    if any(abs(v) <= tolerance_px for v in vectors):
        return {'status': 'stationary', 'evidence': evidence}
    if vectors[0] * vectors[1] >= 0:
        return {'status': 'continuous', 'evidence': evidence}
    if _scoped(out_id, (out[-1]['time'], inc[0]['time']), intentional_axis_changes):
        return {'status': 'intentional_axis_change', 'evidence': evidence}
    return {'status': 'reversal', 'evidence': evidence}
