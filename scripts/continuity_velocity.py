"""Measure finite-difference velocity across an explicit Scene3D cut link.

This adapter delegates every position sample to the Scene3D evaluator. It does
not infer entity correspondence or claim an instantaneous derivative.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path

from rig_errors import RigError


def _exact(value, name):
    if isinstance(value, Fraction):
        return value
    if type(value) is int:
        return Fraction(value)
    if isinstance(value, dict) and set(value) == {'numerator', 'denominator'}:
        if type(value['numerator']) is not int or type(value['denominator']) is not int or value['denominator'] <= 0:
            raise ValueError(name + ' must be an exact rational.')
        return Fraction(value['numerator'], value['denominator'])
    raise ValueError(name + ' must be an exact rational number of seconds.')


def _rational(value):
    return {'numerator': value.numerator, 'denominator': value.denominator}


def _unavailable(reason, *, units=None, tolerance=None):
    return {'available': False, 'status': 'unavailable', 'reason': reason,
            'measurement_kind': None, 'units': units, 'tolerance': tolerance}


def _mapping_linear(mapping):
    """Validate an invertible finite affine map and return its linear part."""
    if isinstance(mapping, dict) and {'translation', 'rotation', 'scale'} <= set(mapping):
        try:
            from rig_math import compose
            mapping = compose(mapping['translation'], mapping['rotation'], mapping['scale']).tolist()
        except (TypeError, ValueError, OverflowError):
            return None
    try:
        rows = [list(row) for row in mapping]
        if len(rows) != 4 or any(len(row) != 4 for row in rows):
            return None
        matrix = [[float(value) for value in row] for row in rows]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for row in matrix for value in row):
        return None
    if any(abs(matrix[3][i] - expected) > 1e-12 for i, expected in enumerate((0., 0., 0., 1.))):
        return None
    a = [row[:3] for row in matrix[:3]]
    det = (a[0][0] * (a[1][1]*a[2][2]-a[1][2]*a[2][1])
           - a[0][1] * (a[1][0]*a[2][2]-a[1][2]*a[2][0])
           + a[0][2] * (a[1][0]*a[2][1]-a[1][1]*a[2][0]))
    return a if math.isfinite(det) and abs(det) > 1e-12 else None


def _vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('Evaluated world position is not a 3-vector.')
    result = [float(component) for component in value]
    if not all(math.isfinite(component) for component in result):
        raise ValueError('Evaluated world position is nonfinite.')
    return result


def _sample_side(project, side, *, outgoing, source_root):
    from scene3d_evaluate import evaluate_scene
    from scene3d_contracts import load_project

    required = {'scene', 'shot', 'node', 'sample_times'}
    if not isinstance(side, dict) or not required <= set(side):
        raise ValueError('A side must explicitly identify scene, shot, node and sample_times.')
    if side.get('available') is False:
        raise ValueError('gap')
    if side.get('discontinuity') in ('gap', 'jump'):
        raise ValueError(side['discontinuity'])
    raw_times = side['sample_times']
    if not isinstance(raw_times, (list, tuple)):
        raise ValueError('sample_times must be a sequence of exact seconds.')
    times = [_exact(value, 'sample time') for value in raw_times]
    if len(times) < 2:
        raise ValueError('insufficient-samples')
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Sample times must be strictly increasing.')
    if isinstance(project, (str, Path)):
        if source_root is None:
            source_root = project
        bundle = load_project(project)
    else:
        bundle = project
    if not isinstance(bundle, dict) or 'documents' not in bundle:
        raise ValueError('Expected a verified Scene3D project or bundle.')
    if side['shot'] in bundle['documents']:
        shot_doc = bundle['documents'][side['shot']]
    else:
        matches = [document for document in bundle['documents'].values()
                   if document.get('kind') == 'scene3d-shot' and document.get('id') == side['shot']]
        if len(matches) != 1:
            raise ValueError('Shot selector does not identify exactly one shot.')
        shot_doc = matches[0]
    rate = Fraction(shot_doc['fps']['numerator'], shot_doc['fps']['denominator'])
    duration_seconds = Fraction(shot_doc['duration_frames'], 1) / rate
    if any(time < 0 or time >= duration_seconds for time in times):
        raise ValueError('Samples must lie inside the half-open shot interval.')
    selected_times = times[-2:] if outgoing else times[:2]
    records = []
    for time in selected_times:
        frame = time * rate
        evaluation = evaluate_scene(bundle, side['scene'], side['shot'], frame, source_root=source_root)
        if side['node'] not in evaluation['nodes']:
            raise ValueError('Mapped node is absent from evaluated scene.')
        world_matrix = evaluation['nodes'][side['node']]['world_matrix']
        position = [world_matrix[row][3] for row in range(3)]
        records.append({'time': _rational(time), 'frame': _rational(frame),
                        'evaluation': {'scene': evaluation['scene'], 'shot': evaluation['shot'],
                                       'frame': evaluation['frame'], 'time': evaluation['time']},
                        'world_position': _vector(position)})
    elapsed = float(selected_times[1] - selected_times[0])
    velocity = [(records[1]['world_position'][i] - records[0]['world_position'][i]) / elapsed
                for i in range(3)]
    return {'node': side['node'], 'samples': records, 'velocity': velocity,
            'last_sample_used': records[-1] if outgoing else None}


def measure_cut_velocity(project, link, *, source_root=None):
    """Compare explicit mapped Scene3D cut velocities using exact sample times.

    `link` contains outgoing/incoming side descriptors, a 4x4 affine mapping
    from outgoing to incoming world coordinates, a tolerance and a units label.
    Sample times are exact shot-relative seconds; intervals are half open.
    """
    if not isinstance(link, dict):
        return _unavailable('link must be an explicit mapping.')
    units, tolerance = link.get('units'), link.get('tolerance')
    if link.get('continuous') is False:
        return _unavailable('link is not declared continuous.', units=units, tolerance=tolerance)
    if link.get('gap') or link.get('jump') or link.get('discontinuity') in ('gap', 'jump'):
        return _unavailable('link declares a gap or jump.', units=units, tolerance=tolerance)
    linear = _mapping_linear(link.get('mapping'))
    if linear is None:
        return _unavailable('unsupported-mapping',
                            units=units, tolerance=tolerance)
    if type(tolerance) not in (int, float) or not math.isfinite(float(tolerance)) or tolerance < 0:
        return _unavailable('tolerance must be finite and nonnegative.', units=units, tolerance=tolerance)
    if not isinstance(units, str) or not units:
        return _unavailable('velocity units must be declared.', units=units, tolerance=tolerance)
    try:
        outgoing = _sample_side(project, link.get('outgoing'), outgoing=True, source_root=source_root)
        incoming = _sample_side(project, link.get('incoming'), outgoing=False, source_root=source_root)
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        reason = str(exc)
        if reason not in ('gap', 'jump', 'insufficient-samples'):
            reason = reason or 'unsupported-evaluation'
        return _unavailable(reason, units=units, tolerance=tolerance)
    except RigError as exc:
        # Typed evaluator refusals stay explicitly unavailable instead of
        # turning unsupported source data into a value.
        return _unavailable('unsupported-evaluation: ' + exc.code, units=units, tolerance=tolerance)
    mapped = [sum(linear[row][column] * outgoing['velocity'][column] for column in range(3))
              for row in range(3)]
    residual = [incoming['velocity'][index] - mapped[index] for index in range(3)]
    magnitude = math.sqrt(sum(component * component for component in residual))
    return {'available': True, 'status': 'measured', 'reason': None,
            'measurement_kind': 'finite-difference', 'units': units, 'tolerance': float(tolerance),
            'outgoing': outgoing, 'incoming': incoming, 'mapped_outgoing_velocity': mapped,
            'residual': residual, 'residual_magnitude': magnitude,
            'within_tolerance': magnitude <= tolerance}
