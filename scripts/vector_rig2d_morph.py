"""Interpolate topology-matched vector-rig shape keys in SVG coordinates."""
from __future__ import annotations

from copy import deepcopy
import math

from rig_errors import RigError
from vector_rig2d_contracts import RIG, validate_contract


def _fail(message):
    raise RigError('VECTOR_MORPH', message, stage='vector-rig2d-morph')


def _mix(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def _align_smooth(vertex):
    """Keep a smooth vertex's handles collinear and on opposite sides."""
    px, py = vertex['point']
    ix, iy = vertex['handle_in']
    ox, oy = vertex['handle_out']
    out = (ox - px, oy - py)
    in_length = math.hypot(ix - px, iy - py)
    out_length = math.hypot(*out)
    if in_length == 0 or out_length == 0:
        _fail('Interpolated smooth vertices need two nonzero tangent handles.')
    scale = in_length / out_length
    vertex['handle_in'] = [px - out[0] * scale, py - out[1] * scale]


def _ease(weight, easing):
    if easing == 'linear':
        return weight
    if easing == 'cubic':
        # Symmetric cubic ease-in-out with zero velocity at either endpoint.
        return weight * weight * (3 - 2 * weight)
    _fail("Easing must be 'linear' or 'cubic'.")


def interpolate_shape_key(rig, shape_key_id, weight, easing='linear'):
    """Return an independent rig copy with a single shape key applied.

    Weight is in [0, 1]. ``cubic`` means symmetric smoothstep, not the
    clip's handle-defined ``cubic-bezier`` easing.
    Unequal vertex counts are left to the subdivision job. The output keeps
    original path IDs, paint, and bone data for ``evaluate_outlines``.
    """
    validate_contract(rig)
    if rig['kind'] != RIG:
        _fail('Expected a vector puppet rig.')
    if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
        _fail('Shape-key weight must be a finite number from 0 to 1.')
    t = _ease(weight, easing)
    key = next((item for item in rig['shape_keys'] if item['id'] == shape_key_id), None)
    if key is None:
        _fail('Shape key ID does not exist in the rig.')
    result = deepcopy(rig)
    paths = {path['id']: path for path in result['paths']}
    for target in key['targets']:
        path = paths.get(target['path'])
        if path is None:
            _fail('Shape-key target path does not exist in the original rig.')
        source_outline, target_outline = path['outline'], target['outline']
        if len(source_outline) != len(target_outline):
            _fail('Shape-key outlines have incompatible subpath counts.')
        blended = []
        for source_sub, target_sub in zip(source_outline, target_outline):
            if source_sub['closed'] != target_sub['closed']:
                _fail('Shape-key subpaths must agree on closed flags.')
            if len(source_sub['vertices']) != len(target_sub['vertices']):
                _fail('Shape-key topology has unequal vertex counts; subdivide paths before interpolation.')
            vertices = []
            for source_vertex, target_vertex in zip(source_sub['vertices'], target_sub['vertices']):
                if source_vertex['mode'] != target_vertex['mode']:
                    _fail('Shape-key topology has incompatible corner and smooth vertex modes.')
                vertex = {'mode': source_vertex['mode']}
                for name in ('point', 'handle_in', 'handle_out'):
                    vertex[name] = _mix(source_vertex[name], target_vertex[name], t)
                if vertex['mode'] == 'smooth' and t not in (0, 1):
                    _align_smooth(vertex)
                vertices.append(vertex)
            blended.append({'closed': source_sub['closed'], 'vertices': vertices})
        path['outline'] = blended
    return result

