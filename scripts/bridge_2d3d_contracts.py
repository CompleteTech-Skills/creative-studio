"""Offline v1 projection contracts; no rendering or framing is performed.

Viewport is [x, y, width, height] in output-cell pixels, with a top-left
origin. Frame times are cumulative integer milliseconds from clip time zero.
The view matrix is row-major, world-to-camera, right-handed and affine.
Profile hashes identify the normalized profile returned by validate_profile;
request hashes identify the complete request using asset_contracts.hash_object.
Clip names must be checked against the caller's authenticated source inventory.
"""
from __future__ import annotations

import math
from copy import deepcopy

from jsonschema import Draft202012Validator
from asset_contracts import hash_object
from profile_spec import validate_profile


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def schemas():
    """Return independent draft-2020-12 schemas for the two v1 documents."""
    sha = {'type': 'string', 'pattern': r'^[0-9a-f]{64}(?![\s\S])'}
    state = {'type': 'string', 'pattern': r'^[a-z0-9][a-z0-9-]*(?![\s\S])'}
    clip = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}(?![\s\S])'}
    source = _object({'kind': {'enum': ['RigAsset', 'Model3D']}, 'sha256': sha,
                      'derived_from_3d': {'const': True}})
    num = {'type': 'number'}
    frame = _object({'index': {'type': 'integer', 'minimum': 0},
                     'time_ms': {'type': 'integer', 'minimum': 0}, 'sha256': sha})
    row = _object({'state': state, 'clip': clip,
                   'frames': {'type': 'array', 'minItems': 1, 'items': frame}})
    spec = _object({'schema_version': {'type': 'integer', 'const': 1},
        'kind': {'const': 'bridge-3d-to-2d-spec'}, 'source': source,
        'profile_sha256': sha,
        'clips': {'type': 'object', 'minProperties': 1, 'propertyNames': state,
                  'additionalProperties': clip},
        'camera': _object({'azimuth_degrees': {'type': 'number', 'minimum': -360, 'maximum': 360},
                           'elevation_degrees': {'type': 'number', 'minimum': -90, 'maximum': 90}}),
        'margin': {'type': 'number', 'minimum': 0, 'maximum': 1},
        'supersample': {'type': 'integer', 'minimum': 1, 'maximum': 4},
        'resampling': {'enum': ['nearest', 'bilinear', 'bicubic', 'lanczos']}})
    receipt = _object({'schema_version': {'type': 'integer', 'const': 1},
        'kind': {'const': 'bridge-sprite-sheet-receipt'}, 'request_sha256': sha,
        'source': source,
        'view_matrix': {'type': 'array', 'minItems': 4, 'maxItems': 4,
            'items': {'type': 'array', 'minItems': 4, 'maxItems': 4, 'items': num}},
        'viewport': {'type': 'array', 'minItems': 4, 'maxItems': 4,
                     'items': {'type': 'integer', 'minimum': 0}},
        'rows': {'type': 'array', 'minItems': 1, 'items': row}})
    result = {'bridge-3d-to-2d-spec': spec, 'bridge-sprite-sheet-receipt': receipt}
    for schema in result.values():
        schema['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    return deepcopy(result)


def _structural(document, kind):
    errors = list(Draft202012Validator(schemas()[kind]).iter_errors(document))
    if errors:
        raise ValueError('invalid ' + kind + ': ' + errors[0].message)


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    if type(value) in (int, float):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    return True


def validate_request(request, profile, available_clips):
    """Validate request and its binding to a profile and source clip inventory."""
    _structural(request, 'bridge-3d-to-2d-spec')
    if not _finite(request):
        raise ValueError('request contains nonfinite numbers')
    profile = validate_profile(profile)
    if request['profile_sha256'] != hash_object(profile):
        raise ValueError('profile hash differs')
    states = {state['id'] for state in profile['states']}
    if set(request['clips']) != states or not set(request['clips'].values()) <= set(available_clips):
        raise ValueError('state mapping or source clip inventory differs')
    return request


def validate_receipt(receipt, request, profile, available_clips):
    """Check receipt structure and relationships; frame bytes are not accessed."""
    validate_request(request, profile, available_clips)
    _structural(receipt, 'bridge-sprite-sheet-receipt')
    if not _finite(receipt):
        raise ValueError('receipt contains nonfinite numbers')
    profile = validate_profile(profile)
    if receipt['request_sha256'] != hash_object(request) or receipt['source'] != request['source']:
        raise ValueError('receipt source or request differs')
    layout = profile['layout']
    if receipt['viewport'] != [0, 0, layout['cell_width'], layout['cell_height']]:
        raise ValueError('viewport differs from output cell')
    matrix = receipt['view_matrix']
    close = lambda a, b: math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
    if matrix[3] != [0, 0, 0, 1]:
        raise ValueError('view matrix is not affine')
    axes = [row[:3] for row in matrix[:3]]
    if any(not close(sum(a*b for a, b in zip(axes[i], axes[j])), int(i == j))
           for i in range(3) for j in range(3)):
        raise ValueError('view matrix axes are not orthonormal')
    a, b, c = axes
    determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if not close(determinant, 1):
        raise ValueError('view matrix must be right-handed')
    if len(receipt['rows']) != len(profile['states']):
        raise ValueError('row count differs from profile')
    for row, state in zip(receipt['rows'], profile['states']):
        if row['state'] != state['id'] or row['clip'] != request['clips'][state['id']]:
            raise ValueError('row or clip differs from request')
        if len(row['frames']) != state['frames']:
            raise ValueError('frame count differs from profile')
        time_ms = 0
        for index, (frame, duration) in enumerate(zip(row['frames'], state['durations'])):
            if frame['index'] != index or frame['time_ms'] != time_ms:
                raise ValueError('frame index or sample time differs from profile')
            time_ms += duration
    return receipt
