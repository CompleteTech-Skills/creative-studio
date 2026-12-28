"""Offline validation for a small, ordered OpenCAD recipe language.

Dimensions are positive numbers or {"param": identifier} references to bounded
numeric parameters. Boolean operations use earlier operation IDs as left and
right operands; their order matters, especially for cut. The result names an
operation. Overrides replace parameter defaults in the returned copy. No CAD
geometry, expressions, files or external processes are evaluated here.
"""
from copy import deepcopy

from opencad_contracts import LIMITS
from rig_errors import RigError, finite_json, require

MAX_OPERATIONS = 256


def recipe_schema():
    """Return a fresh Draft 2020-12 schema for the supported recipe subset."""
    identifier = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}(?![\s\S])'}
    positive = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9}

    def closed(properties):
        return {'type': 'object', 'properties': properties,
                'required': list(properties), 'additionalProperties': False}

    dimension = {'anyOf': [positive, closed({'param': identifier})]}
    variants = []
    for op, names in (('box', ('width', 'depth', 'height')),
                      ('cylinder', ('radius', 'height')), ('sphere', ('radius',))):
        variants.append(closed({'id': identifier, 'op': {'const': op},
                                **{name: dimension for name in names}}))
    for op in ('union', 'cut', 'intersect'):
        variants.append(closed({'id': identifier, 'op': {'const': op},
                                'left': identifier, 'right': identifier}))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': 'OpenCAD recipe subset v1',
            **closed({'schema_version': {'type': 'integer', 'const': 1},
                      'kind': {'const': 'opencad-recipe'}, 'id': identifier,
                      'parameters': {'type': 'object', 'maxProperties': LIMITS['parameters'],
                                     'propertyNames': identifier,
                                     'additionalProperties': closed({'default': positive,
                                                                     'min': positive, 'max': positive})},
                      'operations': {'type': 'array', 'minItems': 1, 'maxItems': MAX_OPERATIONS,
                                     'items': {'oneOf': variants}},
                      'result': identifier})}


def validate_recipe(value, overrides=None):
    """Validate and return an independent recipe copy with overrides applied.

    Override names must be declared parameters, and every default/override must
    lie within its declared inclusive positive bounds. References are kept as
    data for a future consumer; only primitive dimension references are allowed.
    Failures use the shared RigError diagnostic contract.
    """
    finite_json(value)
    if overrides is None:
        overrides = {}
    finite_json(overrides)
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('OPENCAD_DEPENDENCY', 'Install requirements-rig.txt for validation.', stage='opencad') from exc
    error = next(Draft202012Validator(recipe_schema()).iter_errors(value), None)
    if error:
        raise RigError('OPENCAD_SCHEMA', error.message[:2048], stage='opencad',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    require(isinstance(overrides, dict), 'OPENCAD_PARAMETER', 'Overrides must be an object.', stage='opencad')
    parameters = value['parameters']
    require(all(name in parameters for name in overrides), 'OPENCAD_PARAMETER',
            'Overrides must name declared parameters.', stage='opencad')
    for name, spec in parameters.items():
        require(spec['min'] <= spec['default'] <= spec['max'], 'OPENCAD_PARAMETER',
                'Parameter default must lie within its bounds.', stage='opencad', asset=name)
        if name in overrides:
            number = overrides[name]
            require(isinstance(number, (int, float)) and not isinstance(number, bool)
                    and spec['min'] <= number <= spec['max'], 'OPENCAD_PARAMETER',
                    'Parameter override must be a number within its bounds.', stage='opencad', asset=name)
    seen = set()
    for operation in value['operations']:
        identifier = operation['id']
        require(identifier not in seen, 'OPENCAD_RECIPE_ID', 'Operation IDs must be unique.', stage='opencad', asset=identifier)
        if operation['op'] in ('union', 'cut', 'intersect'):
            require(operation['left'] in seen and operation['right'] in seen, 'OPENCAD_RECIPE_OPERAND',
                    'Boolean operands must reference earlier operations.', stage='opencad', asset=identifier)
        else:
            for dimension in (v for k, v in operation.items() if k not in ('id', 'op')):
                if isinstance(dimension, dict):
                    require(dimension['param'] in parameters, 'OPENCAD_PARAMETER',
                            'Dimension references an unknown parameter.', stage='opencad', asset=identifier)
        seen.add(identifier)
    require(value['result'] in seen, 'OPENCAD_RECIPE_RESULT', 'Result must reference an operation.', stage='opencad')
    result = deepcopy(value)
    for name, number in overrides.items():
        result['parameters'][name] = {**result['parameters'][name], 'default': number}
    return result
