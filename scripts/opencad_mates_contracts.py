"""Standalone CAD datum and mate contracts, version 1.

A datum set belongs to one part. Points are local metres; directions are local
unit vectors. A graph names its grounded part and references datums by the
pair (part_id, datum id). Flip reverses endpoint orientation; offsets are in
metres or radians. Validation admits loops and does not solve constraints.

Plane normals and axis-like directions use the same direction field. A point
has no direction. Compatible types are deliberately restricted to the geometry
needed by each mate; they do not imply any solver or manufacturing approval.
"""
from copy import deepcopy
import math

from jsonschema import Draft202012Validator

DIALECT = 'https://json-schema.org/draft/2020-12/schema'
ID = {'type': 'string', 'minLength': 1, 'maxLength': 128,
      'pattern': r'^[A-Za-z0-9_][A-Za-z0-9_.:-]*(?![\s\S])'}
VECTOR = {'type': 'array', 'minItems': 3, 'maxItems': 3,
          'items': {'type': 'number'}}
DATUM_TYPES = ('plane', 'axis', 'point', 'cylindrical_face', 'bolt_circle')
MATE_TYPES = ('coplanar', 'concentric', 'coaxial', 'distance_offset',
              'angle_offset', 'gear_mesh')
AXIAL = frozenset(('axis', 'cylindrical_face', 'bolt_circle'))
COMPATIBLE = {
    'coplanar': (frozenset(('plane',)), frozenset(('plane',))),
    'coaxial': (AXIAL, AXIAL),
    'concentric': (AXIAL, AXIAL),
    'distance_offset': (frozenset(('point', 'plane')), frozenset(('point', 'plane'))),
    'angle_offset': (frozenset(('plane',)) | AXIAL, frozenset(('plane',)) | AXIAL),
    'gear_mesh': (AXIAL, AXIAL),
}


def _object(properties, required):
    return {'type': 'object', 'properties': properties, 'required': required,
            'additionalProperties': False}


def schemas():
    """Return independent draft-2020-12 schemas keyed by document kind."""
    datum = _object({'id': ID, 'type': {'enum': list(DATUM_TYPES)},
                     'point_m': VECTOR, 'direction': VECTOR},
                    ['id', 'type', 'point_m'])
    datum['allOf'] = [
        {'if': {'properties': {'type': {'const': 'point'}}, 'required': ['type']},
         'then': {'not': {'required': ['direction']}},
         'else': {'required': ['direction']}}
    ]
    mate = _object({'type': {'enum': list(MATE_TYPES)}, 'part_a': ID, 'datum_a': ID,
                    'part_b': ID, 'datum_b': ID, 'flip_normal': {'type': 'boolean'},
                    'offset_m': {'type': 'number'}, 'angle_rad': {'type': 'number'}},
                   ['type', 'part_a', 'datum_a', 'part_b', 'datum_b'])
    common = {'schema_version': {'type': 'integer', 'const': 1}}
    datum_set = _object({**common, 'kind': {'const': 'cad-datum-set'}, 'part_id': ID,
                         'datums': {'type': 'array', 'items': datum}},
                        ['schema_version', 'kind', 'part_id', 'datums'])
    graph = _object({**common, 'kind': {'const': 'cad-mate-graph'},
                     'grounded_part_id': ID, 'mates': {'type': 'array', 'items': mate}},
                    ['schema_version', 'kind', 'grounded_part_id', 'mates'])
    return deepcopy({kind: {'$schema': DIALECT, **schema} for kind, schema in
                     (('cad-datum-set', datum_set), ('cad-mate-graph', graph))})


def _validate_schema(value, schema):
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error is not None:
        raise ValueError('Invalid contract: ' + error.message)
    if type(value['schema_version']) is not int:
        raise ValueError('schema_version must be an integer')


def _finite(value):
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def validate_datum_set(datum_set):
    """Validate one part's schema, unique identifiers and local geometry."""
    _validate_schema(datum_set, schemas()['cad-datum-set'])
    seen = set()
    for datum in datum_set['datums']:
        if datum['id'] in seen:
            raise ValueError('Duplicate datum id within part: ' + datum['id'])
        seen.add(datum['id'])
        for field in ('point_m', 'direction'):
            if field in datum and not all(_finite(n) for n in datum[field]):
                raise ValueError('Nonfinite datum geometry')
        if 'direction' in datum and not math.isclose(math.hypot(*datum['direction']), 1.0,
                                                       rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError('Datum direction must be unit length')
    return datum_set


def validate_mate_graph(graph, datum_sets):
    """Validate a graph against part-owned datum sets; return it on success.

    A closed constraint loop is valid input. This checks references and types,
    not connectivity, consistency, degrees of freedom, or a geometric solution.
    """
    _validate_schema(graph, schemas()['cad-mate-graph'])
    parts = {}
    for datum_set in datum_sets:
        validate_datum_set(datum_set)
        part = datum_set['part_id']
        if part in parts:
            raise ValueError('Duplicate part id: ' + part)
        parts[part] = {datum['id']: datum for datum in datum_set['datums']}
    if graph['grounded_part_id'] not in parts:
        raise ValueError('Grounded part is missing')
    for mate in graph['mates']:
        if mate['part_a'] == mate['part_b']:
            raise ValueError('Mate endpoints must belong to different parts')
        endpoints = []
        for suffix in ('a', 'b'):
            part, datum = mate['part_' + suffix], mate['datum_' + suffix]
            if part not in parts or datum not in parts[part]:
                raise ValueError('Missing part or datum reference')
            endpoints.append(parts[part][datum]['type'])
        allowed = COMPATIBLE[mate['type']]
        if any(kind not in allowed[i] for i, kind in enumerate(endpoints)):
            raise ValueError('Incompatible datum type for mate')
        if mate['type'] == 'distance_offset' and endpoints[0] != endpoints[1]:
            raise ValueError('Distance endpoints must have matching types')
        for field in ('offset_m', 'angle_rad'):
            if field in mate and not _finite(mate[field]):
                raise ValueError('Nonfinite mate offset')
        if 'offset_m' in mate and mate['type'] not in ('coplanar', 'distance_offset'):
            raise ValueError('Metric offset is incompatible with mate type')
        if 'angle_rad' in mate and mate['type'] != 'angle_offset':
            raise ValueError('Angular offset is incompatible with mate type')
        if mate['type'] == 'distance_offset' and 'offset_m' not in mate:
            raise ValueError('Distance mate requires offset_m')
        if mate['type'] == 'angle_offset' and 'angle_rad' not in mate:
            raise ValueError('Angle mate requires angle_rad')
    return graph
