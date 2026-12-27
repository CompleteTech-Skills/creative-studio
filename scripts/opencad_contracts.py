"""Offline structural and local semantic checks for OpenCAD build receipts.

A valid receipt is a declaration, not evidence that CAD ran or files match.
"""
from copy import deepcopy
import unicodedata

from portable_paths import is_windows_device_name
from rig_contracts import COORDINATES, arr, obj
from rig_errors import RigError, finite_json, portable_name, require

LIMITS = dict(file_bytes=256 * 1024**2, total_bytes=1024**3, files=4096,
              vertices=1_000_000, triangles=2_000_000, parts=4096,
              memory_bytes=2 * 1024**3, parameters=256, timeout_seconds=300)


def schemas():
    """Return a fresh draft-2020-12 schema for the supported build kind."""
    end = r'(?![\s\S])'
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + end)
    text = dict(type='string', minLength=1, maxLength=256)
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    integer = dict(type='integer', minimum=0, maximum=2_000_000_000)
    file = obj(dict(path=dict(type='string', minLength=1, maxLength=1024),
                    sha256=dict(type='string', pattern=r'^[0-9a-f]{64}' + end),
                    bytes=dict(type='integer', minimum=1, maximum=LIMITS['file_bytes'])))
    nullable_file = {'anyOf': [file, {'type': 'null'}]}
    vec = arr(number, 3, 3)
    part = obj(dict(id=identifier, name=text, vertices=integer, triangles=integer,
                    bounds_m=obj(dict(minimum=vec, maximum=vec))))
    build = obj(dict(
        schema_version=dict(type='integer', const=1), kind={'const': 'opencad-build'},
        id=identifier, version=dict(type='string', pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + end, maxLength=64),
        spec=nullable_file,
        source=obj(dict(format={'enum': ['scad', 'step', 'iges', 'brep', 'fcstd', 'recipe']}, file=file)),
        dependencies=arr(file, 0, LIMITS['files']),
        coordinates=obj(dict(source_basis={'enum': ['canonical', 'right-handed-z-up', 'left-handed-y-up']},
                             unit={'enum': ['mm', 'cm', 'in', 'meter']}, target={'const': deepcopy(COORDINATES)})),
        parameters=dict(type='object', maxProperties=LIMITS['parameters'], propertyNames=identifier,
                        additionalProperties={'anyOf': [number, text, {'type': 'boolean'}]}),
        tessellation={'anyOf': [obj(dict(deflection=positive, angular=positive)), {'type': 'null'}]},
        tools=arr(obj(dict(name=text, version={'anyOf': [text, {'type': 'null'}]})), 1, 32),
        artifacts=arr(obj(dict(format={'enum': ['glb', 'step']}, file=file)), 1, LIMITS['files']),
        parts=arr(part, 1, LIMITS['parts']),
        limits=obj({key: dict(type='integer', minimum=1, maximum=maximum) for key, maximum in LIMITS.items()})))
    return {'opencad-build.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
                                          'title': 'OpenCAD build receipt v1', **build}}


def validate_contract(value):
    """Validate a build receipt without opening files or invoking a CAD backend."""
    finite_json(value)
    require(isinstance(value, dict) and value.get('kind') == 'opencad-build',
            'OPENCAD_KIND', 'Expected an OpenCAD build receipt.', stage='opencad')
    if value.get('parts') == []:
        raise RigError('OPENCAD_PARTS', 'A build receipt must contain at least one part.', stage='opencad')
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('OPENCAD_DEPENDENCY', 'Install requirements-rig.txt for validation.', stage='opencad') from exc
    error = next(Draft202012Validator(schemas()['opencad-build.schema.json']).iter_errors(value), None)
    if error:
        raise RigError('OPENCAD_SCHEMA', error.message[:2048], stage='opencad',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    inputs = ([value['spec']] if value['spec'] is not None else []) + [value['source']['file']] + value['dependencies']
    outputs = [item['file'] for item in value['artifacts']]
    files, aliases = {}, {}
    for item in inputs + outputs:
        path = portable_name(item['path'])
        for part in path.split("/"):
            require(not is_windows_device_name(part), 'OPENCAD_PATH', 'Windows device names cannot be file paths.')
            require(len(part.encode('utf-8')) <= 255, 'OPENCAD_PATH',
                    'Path components cannot exceed 255 UTF-8 bytes.')
        alias = unicodedata.normalize('NFC', path).casefold()
        require(path == unicodedata.normalize('NFC', path), 'OPENCAD_PATH', 'Paths must use Unicode NFC.')
        require(alias not in aliases or aliases[alias] == path, 'OPENCAD_PATH', 'Case-colliding paths.')
        require(path not in files or files[path] == item, 'OPENCAD_PATH', 'Conflicting records for one path.')
        aliases[alias], files[path] = path, item
    for alias in aliases:
        parts = alias.split('/')
        require(all('/'.join(parts[:index]) not in aliases for index in range(1, len(parts))),
                'OPENCAD_PATH', 'A file path cannot also be a directory.')
    output_paths = [item['path'] for item in outputs]
    require(len(set(output_paths)) == len(output_paths) and not set(output_paths).intersection(x['path'] for x in inputs),
            'OPENCAD_OUTPUT', 'Output paths must be unique and distinct from inputs.')
    formats = [item['format'] for item in value['artifacts']]
    require(len(set(formats)) == len(formats), 'OPENCAD_OUTPUT', 'Output formats must be unique.')
    ids = [part['id'] for part in value['parts']]
    require(len(set(ids)) == len(ids), 'OPENCAD_PARTS', 'Part identifiers must be unique.')
    limits = value['limits']
    require(len(files) <= limits['files'] and sum(item['bytes'] for item in files.values()) <= limits['total_bytes']
            and all(item['bytes'] <= limits['file_bytes'] for item in files.values())
            and len(ids) <= limits['parts'] and len(value['parameters']) <= limits['parameters']
            and sum(part['vertices'] for part in value['parts']) <= limits['vertices']
            and sum(part['triangles'] for part in value['parts']) <= limits['triangles'],
            'OPENCAD_LIMIT', 'The receipt exceeds its declared limits.')
    for part in value['parts']:
        bounds = part['bounds_m']
        require(all(a <= b for a, b in zip(bounds['minimum'], bounds['maximum'])),
                'OPENCAD_PARTS', 'Part bounds must be ordered.')
    return value
