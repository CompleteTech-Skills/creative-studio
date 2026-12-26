"""Additive spring-chain v1 contract; importing it loads no numeric backend.

One record describes how chains of bones (tails, ears, scarves, hair) follow the
animated body. Validation checks shape, bounds and internal consistency. Whether the
bones exist is checked against a rig by physics_spring_chain.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'physics-spring'
KIND = 'physics-spring-chain'
OUTPUTS = ('baked', 'additive')
# work counts solver updates: one per bone and substep, and one more for each collider.
LIMITS = dict(chains=64, bones=DEFAULT_LIMITS['bones'], colliders=32, substeps=64, preroll_loops=32,
              work=500_000)


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _schema():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(minimum, maximum):
        return dict(type='number', minimum=minimum, maximum=maximum)

    def whole(minimum, maximum):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    point = arr(number(-1e4, 1e4), 3, 3)
    chain = obj(dict(id=identifier, bones=arr(identifier, 1, LIMITS['bones']),
                     stiffness=number(0, 1e6), damping=number(0, 100), drag=number(0, 1e4),
                     gravity=arr(number(-1e4, 1e4), 3, 3),
                     max_angle_rad=dict(type='number', exclusiveMinimum=0, exclusiveMaximum=math.pi),
                     radius_m=number(0, 1e4)))
    collider = obj(dict(id=identifier, bone=identifier, start_m=point, end_m=_nullable(point),
                        radius_m=dict(type='number', exclusiveMinimum=0, maximum=1e4)))
    fields = dict(schema_version={'const': 1}, kind={'const': KIND}, id=identifier, version=version,
                  substeps=whole(1, LIMITS['substeps']), preroll_loops=whole(0, LIMITS['preroll_loops']),
                  seam_blend=number(0, .5), chains=arr(chain, 1, LIMITS['chains']),
                  colliders=arr(collider, 0, LIMITS['colliders']))
    # The Model3D extension list: later work can attach payloads without a new version.
    document = obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch physics spring chain v1',
            'description': 'Structural validation only; runtime checks unique names, paths and the rig.',
            '$defs': {'file': file}, **document}


def schemas():
    """A fresh Draft 2020-12 schema; callers cannot mutate the canonical definition."""
    return {KIND + '.schema.json': deepcopy(_schema())}


def _check(condition, code, message, asset, **details):
    require(condition, code, message, stage=STAGE, asset=asset, **details)


def _schema_check(value):
    try:
        from jsonschema import Draft202012Validator, validators
        schema = _schema()  # The shared Model3D file record can load Pillow.
    except ImportError as exc:
        raise RigError('SPRING_DEPENDENCY', 'Install Pillow and requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 8.0 an integer, but range() does not accept it.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schema)
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('SPRING_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', error.validator_value
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = [name for name in error.validator_value if name not in error.instance]
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    elif error.context or error.validator == 'pattern':
        expected = None  # A whole schema or a long expression would not help.
    raise RigError('SPRING_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected if expected is None else {error.validator: expected})


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or a rig."""
    finite_json(value)
    require(isinstance(value, dict) and value.get('kind') == KIND, 'SPRING_KIND',
            'Expected a versioned spring-chain document.', stage=STAGE, expected=[KIND])
    _schema_check(value)
    for name in ('chains', 'colliders'):
        seen = set()
        for index, item in enumerate(value[name]):
            _check(item['id'] not in seen, 'SPRING_DUPLICATE', 'IDs must be unique.', f'/{name}/{index}/id')
            seen.add(item['id'])
    seen = set()
    for index, chain in enumerate(value['chains']):
        for place, bone in enumerate(chain['bones']):
            _check(bone not in seen, 'SPRING_DUPLICATE', 'A bone can move in only one place of one chain.',
                   f'/chains/{index}/bones/{place}')
            seen.add(bone)
    files, aliases = {}, {}
    for index, item in enumerate(value.get('extensions', [])):
        where, payload = f'/extensions/{index}/payload', item['payload']
        path = portable_name(payload['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
               'SPRING_PATH', 'Paths must use Unicode NFC and must not case-collide.', where)
        _check(files.setdefault(path, payload) == payload, 'SPRING_HASH_CONFLICT',
               'Conflicting records for the same path.', where)
    return value
