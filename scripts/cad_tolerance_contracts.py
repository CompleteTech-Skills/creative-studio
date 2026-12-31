"""Offline v1 contracts for GD&T feature frames and directional tolerance stacks."""
from __future__ import annotations

from copy import deepcopy
import math
import re

from rig_errors import RigError, finite_json

FEATURE = 'gdt-feature-spec'
STACK = 'tolerance-stackup-spec'
KINDS = (FEATURE, STACK)
MAX_SAMPLES = 100_000


def _obj(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else list(required), 'additionalProperties': False}


def _number(minimum=0, maximum=1_000_000):
    return {'type': 'number', 'minimum': minimum, 'maximum': maximum}


def _definitions():
    identifier = {'type': 'string', 'minLength': 1, 'maxLength': 64,
                  'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,63}(?![\s\S])'}
    datum = {'enum': ['A', 'B', 'C']}
    datum_dependency = _obj(dict(datum=datum,
        references={'type': 'array', 'items': datum, 'minItems': 0, 'maxItems': 3, 'uniqueItems': True}))
    frame = _obj(dict(
        characteristic={'enum': ['flatness', 'perpendicularity', 'parallelism', 'concentricity',
                                 'true_position', 'profile_surface']},
        tolerance_zone={'enum': ['diametral', 'bilateral', 'unilateral']},
        tolerance_m=_number(), material_modifier={'enum': ['MMC', 'LMC', 'RFS']},
        datums={'type': 'array', 'items': datum, 'minItems': 0, 'maxItems': 3, 'uniqueItems': True}))
    feature_properties = dict(schema_version={'const': 1}, kind={'const': FEATURE}, unit={'const': 'meter'}, id=identifier,
        feature_control_frame=frame, feature_size=_obj(dict(min_m=_number(), max_m=_number())),
        datum_dependencies={'type': 'array', 'items': datum_dependency, 'minItems': 0, 'maxItems': 3})
    feature = _obj(feature_properties, required=[key for key in feature_properties if key != 'datum_dependencies'])
    contributor = _obj(dict(id=identifier, nominal_m=_number(), plus_tol_m=_number(),
                            minus_tol_m=_number(), sign={'enum': [-1, 1]},
                            distribution={'enum': ['normal', 'uniform', 'triangular']}))
    stack = _obj(dict(schema_version={'const': 1}, kind={'const': STACK}, unit={'const': 'meter'}, id=identifier,
                      contributors={'type': 'array', 'items': contributor, 'minItems': 1, 'maxItems': 1024},
                      target_gap=_obj(dict(min_m=_number(-1_000_000, 1_000_000),
                                           max_m=_number(-1_000_000, 1_000_000))),
                      cpk_target={'type': 'number', 'exclusiveMinimum': 0, 'maximum': 100},
                      sample_count={'type': 'integer', 'minimum': 1, 'maximum': MAX_SAMPLES}))
    return {FEATURE: feature, STACK: stack}


def schemas():
    """Return fresh Draft 2020-12 schemas for the two v1 records."""
    return {f'{kind}.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': f'{kind} v1', **deepcopy(schema)} for kind, schema in _definitions().items()}


def validate_contract(value):
    """Validate structure and semantic combinations; return the input mapping."""
    finite_json(value)
    if not isinstance(value, dict):
        raise RigError('CAD_TOLERANCE_SCHEMA', 'Record must be a JSON object.')
    kind = value.get('kind')
    if kind not in KINDS:
        raise RigError('CAD_TOLERANCE_KIND', 'kind must be gdt-feature-spec or tolerance-stackup-spec.')
    _shape(value, _definitions()[kind], '')
    if kind == FEATURE:
        frame = value['feature_control_frame']
        datums = frame['datums']
        if len(datums) != len(set(datums)):
            raise RigError('CAD_TOLERANCE_DATUM_DUPLICATE', 'Datum references must be unique.', asset='/feature_control_frame/datums')
        if frame['characteristic'] == 'flatness' and datums:
            raise RigError('CAD_TOLERANCE_EXTERNAL_DATUM', 'Flatness cannot reference external datums.',
                           asset='/feature_control_frame/datums')
        size = value['feature_size']
        if size['min_m'] > size['max_m']:
            raise RigError('CAD_TOLERANCE_LIMIT_ORDER', 'feature_size min_m must not exceed max_m.', asset='/feature_size')
        if frame['tolerance_zone'] == 'diametral' and frame['characteristic'] not in ('true_position', 'concentricity'):
            raise RigError('CAD_TOLERANCE_ZONE', 'Diametral zones require true_position or concentricity.',
                           asset='/feature_control_frame/tolerance_zone')
        if frame['material_modifier'] != 'RFS' and frame['characteristic'] in ('flatness', 'profile_surface'):
            raise RigError('CAD_TOLERANCE_MODIFIER', 'MMC/LMC modifiers require a size-related control.',
                           asset='/feature_control_frame/material_modifier')
        _validate_datum_dependencies(value.get('datum_dependencies', []), datums)
    else:
        if value['target_gap']['min_m'] > value['target_gap']['max_m']:
            raise RigError('CAD_TOLERANCE_LIMIT_ORDER', 'target_gap min_m must not exceed max_m.', asset='/target_gap')
        ids = [c['id'] for c in value['contributors']]
        if len(ids) != len(set(ids)):
            raise RigError('CAD_TOLERANCE_CONTRIBUTOR_DUPLICATE', 'Contributor ids must be unique.', asset='/contributors')
    return value


def validate(value, kind=None):
    """Compatibility alias that can assert an expected record kind."""
    if kind is not None and isinstance(value, dict) and value.get('kind') != kind:
        raise RigError('CAD_TOLERANCE_KIND', f'Expected {kind}.')
    return validate_contract(value)


def _shape(value, schema, path):
    typ = schema.get('type')
    checks = {'object': lambda x: isinstance(x, dict), 'array': lambda x: isinstance(x, list),
              'string': lambda x: isinstance(x, str),
              'integer': lambda x: isinstance(x, int) and not isinstance(x, bool),
              'number': lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)}
    if typ and not checks[typ](value):
        raise RigError('CAD_TOLERANCE_SCHEMA', f'Expected {typ}.', asset=path or '/')
    if 'const' in schema and (type(value) is not type(schema['const']) or value != schema['const']):
        raise RigError('CAD_TOLERANCE_SCHEMA', f'Expected {schema["const"]!r}.', asset=path or '/')
    if 'enum' in schema and not any(type(value) is type(item) and value == item for item in schema['enum']):
        raise RigError('CAD_TOLERANCE_SCHEMA', f'Expected one of {schema["enum"]}.', asset=path or '/')
    if typ in ('integer', 'number'):
        if not math.isfinite(value) or value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf) or value <= schema.get('exclusiveMinimum', -math.inf):
            raise RigError('CAD_TOLERANCE_RANGE', 'Number is outside its permitted range.', asset=path or '/')
    if typ == 'string' and not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', math.inf):
        raise RigError('CAD_TOLERANCE_SCHEMA', 'String length is outside its permitted range.', asset=path or '/')
    if typ == 'string' and 'pattern' in schema and re.fullmatch(schema['pattern'], value) is None:
        raise RigError('CAD_TOLERANCE_SCHEMA', 'String does not match the required pattern.', asset=path or '/')
    if typ == 'array':
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', math.inf):
            raise RigError('CAD_TOLERANCE_SCHEMA', 'Array length is outside its permitted range.', asset=path or '/')
        for index, item in enumerate(value):
            _shape(item, schema['items'], f'{path}/{index}')
        if schema.get('uniqueItems') and len(value) != len(set(value)):
            raise RigError('CAD_TOLERANCE_DATUM_DUPLICATE', 'Datum references must be unique.', asset=path or '/')
    if typ == 'object':
        props = schema['properties']
        missing, extra = [k for k in schema['required'] if k not in value], sorted(set(value) - set(props))
        if missing or extra:
            raise RigError('CAD_TOLERANCE_SCHEMA', f'Missing fields {missing}; unknown fields {extra}.', asset=path or '/')
        for key, item in value.items():
            _shape(item, props[key], f'{path}/{key}')


def _validate_datum_dependencies(dependencies, frame_datums):
    """Reject repeated datum declarations, dangling edges, and dependency cycles."""
    graph = {}
    for item in dependencies:
        datum = item['datum']
        if datum in graph:
            raise RigError('CAD_TOLERANCE_DATUM_DUPLICATE', 'Datum dependency declarations must be unique.',
                           asset='/datum_dependencies')
        graph[datum] = item['references']
    declared = set(frame_datums) | set(graph)
    for source, targets in graph.items():
        if any(target not in declared for target in targets):
            raise RigError('CAD_TOLERANCE_DATUM_REFERENCE', 'Datum dependency points to an undeclared datum.',
                           asset=f'/datum_dependencies/{source}')
    visiting, visited = set(), set()
    def visit(datum):
        if datum in visiting:
            raise RigError('CAD_TOLERANCE_DATUM_CYCLE', 'Datum dependency references must be acyclic.',
                           asset='/datum_dependencies')
        if datum in visited:
            return
        visiting.add(datum)
        for target in graph.get(datum, []):
            visit(target)
        visiting.remove(datum)
        visited.add(datum)
    for datum in graph:
        visit(datum)
