"""Offline v1 robotics records. Validation does not run or import a simulator.

Extrinsics are a row-major homogeneous camera-to-world transform. Distances are
in meters, angles in radians; randomization values are inclusive ordered bounds.
Schemas describe structure; validate also enforces uniqueness and rigid transforms.
"""
import math
from decimal import Decimal

MAX_FILE_BYTES = 1024 * 1024
MAX_JOINTS = 1024
MODALITIES = ('rgb', 'depth_m_f32', 'semantic_mask', 'instance_mask', 'coco_bbox_2d', 'bbox_3d')


def obj(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def array(items, minimum, maximum):
    return {'type': 'array', 'items': items, 'minItems': minimum, 'maxItems': maximum}


number = {'type': 'number', 'minimum': -1e12, 'maximum': 1e12}
positive = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e12}
nonnegative = {'type': 'number', 'minimum': 0, 'maximum': 1e12}
identifier = {'type': 'string', 'minLength': 1, 'maxLength': 128, 'pattern': r'^[A-Za-z0-9][A-Za-z0-9._:-]*$'}
joint = obj({'joint_id': identifier, 'control_mode': {'enum': ['position', 'velocity', 'torque']},
             'max_torque_nm': positive, 'max_velocity_rad_s': positive, 'kp': nonnegative,
             'kv': nonnegative, 'damping': nonnegative, 'armature': nonnegative,
             'gear_ratio': positive, 'friction_loss': nonnegative})
intrinsics = obj({'width': {'type': 'integer', 'minimum': 1, 'maximum': 65536},
                  'height': {'type': 'integer', 'minimum': 1, 'maximum': 65536},
                  'fx': positive, 'fy': positive, 'cx': number, 'cy': number})
SCHEMAS = {
    'actuator-dynamics-profile': obj({'schema_version': {'const': 1},
        'kind': {'const': 'actuator-dynamics-profile'}, 'joints': array(joint, 1, MAX_JOINTS)}),
    'synthetic-dataset-spec': obj({'schema_version': {'const': 1},
        'kind': {'const': 'synthetic-dataset-spec'}, 'coordinate_units': {'const': 'meter'},
        'camera': obj({'intrinsics': intrinsics, 'extrinsics': array(array(number, 4, 4), 4, 4)}),
        'modalities': dict(array({'enum': list(MODALITIES)}, 1, len(MODALITIES)), uniqueItems=True),
        'randomization': {'type': 'object', 'maxProperties': 128,
                          'propertyNames': identifier, 'additionalProperties': array(number, 2, 2)}}),
}
for name, schema in SCHEMAS.items():
    schema['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    schema['title'] = name


def _check(value, schema, path='$'):
    """Evaluate the deliberately small JSON Schema vocabulary used above."""
    import re
    def fail(message):
        raise ValueError(f'{path}: {message}')
    if 'const' in schema:
        expected = schema['const']
        numeric = (isinstance(expected, (int, float, Decimal)) and not isinstance(expected, bool)
                   and isinstance(value, (int, float, Decimal)) and not isinstance(value, bool))
        if isinstance(value, Decimal) and not value.is_finite():
            fail('expected finite number')
        if value != expected or (not numeric and type(value) is not type(expected)):
            fail('unexpected value')
    if 'enum' in schema and value not in schema['enum']:
        fail('unexpected value')
    kind = schema.get('type')
    if kind == 'object':
        if not isinstance(value, dict): fail('expected object')
        if len(value) > schema.get('maxProperties', 10000): fail('too many properties')
        properties = schema.get('properties', {})
        if any(key not in value for key in schema.get('required', [])): fail('missing required property')
        for key, item in value.items():
            if not isinstance(key, str): fail('property name must be a string')
            if 'propertyNames' in schema: _check(key, schema['propertyNames'], path)
            rule = properties.get(key, schema.get('additionalProperties', True))
            if rule is False: fail('unknown property ' + key)
            if isinstance(rule, dict): _check(item, rule, path + '.' + key)
    elif kind == 'array':
        if not isinstance(value, list): fail('expected array')
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', 10000): fail('invalid array length')
        for i, item in enumerate(value): _check(item, schema['items'], f'{path}[{i}]')
        if schema.get('uniqueItems') and any(value[i] == value[j] for i in range(len(value)) for j in range(i)):
            fail('repeated item')
    elif kind == 'string':
        if not isinstance(value, str): fail('expected string')
        if not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', 10000): fail('invalid string length')
        if 'pattern' in schema and not re.fullmatch(schema['pattern'], value): fail('invalid string')
    elif kind in ('number', 'integer'):
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            fail('expected ' + kind)
        try:
            if not (value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)):
                fail('expected finite number')
        except OverflowError:
            fail('number out of range')
        if kind == 'integer' and ((isinstance(value, float) and not value.is_integer()) or
                                  (isinstance(value, Decimal) and value != value.to_integral_value())):
            fail('expected integer')
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf) or value <= schema.get('exclusiveMinimum', -math.inf):
            fail('number out of range')


def validate(record):
    """Raise ValueError for an invalid record, otherwise return None."""
    if not isinstance(record, dict) or not isinstance(record.get('kind'), str) or record['kind'] not in SCHEMAS:
        raise ValueError('unknown record kind')
    _check(record, SCHEMAS[record['kind']])
    if record['kind'] == 'actuator-dynamics-profile':
        ids = [j['joint_id'] for j in record['joints']]
        if len(ids) != len(set(ids)): raise ValueError('repeated joint identity')
    else:
        matrix = record['camera']['extrinsics']
        if any(matrix[3][i] != (1 if i == 3 else 0) for i in range(4)):
            raise ValueError('extrinsics must be homogeneous')
        rows = [[float(value) for value in row[:3]] for row in matrix[:3]]
        for i in range(3):
            for j in range(3):
                if abs(sum(rows[i][k] * rows[j][k] for k in range(3)) - (1 if i == j else 0)) > 1e-7:
                    raise ValueError('extrinsics rotation must be orthonormal')
        a, b, c = rows
        determinant = (a[0] * (b[1]*c[2]-b[2]*c[1]) - a[1] * (b[0]*c[2]-b[2]*c[0]) + a[2] * (b[0]*c[1]-b[1]*c[0]))
        if abs(determinant - 1) > 1e-7: raise ValueError('extrinsics rotation must be proper')
        if any(bounds[0] > bounds[1] for bounds in record['randomization'].values()):
            raise ValueError('randomization bounds must be ordered')
