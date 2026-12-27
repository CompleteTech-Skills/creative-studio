"""Subdivision and displacement request contracts; no geometry is executed."""
from copy import deepcopy
from functools import lru_cache
import math

from rig_contracts import obj
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
SURFACE, DISPLACEMENT = KINDS = ('subd-surface-spec', 'multires-displacement-spec')
LIMITS = dict(record_bytes=1024 * 1024, creases=10000, vertex_index=10000000,
              max_output_polygons=10000000, reference_length=1024)
STAGE = 'subd-retopo'


@lru_cache(maxsize=1)
def _definitions():
    index = dict(type='integer', minimum=0, maximum=LIMITS['vertex_index'])
    weight = dict(type='number', minimum=0, maximum=1)
    vertices = dict(type='array', minItems=2, maxItems=2, items=index)
    vertex_crease = obj(dict(vertex=index, weight=weight))
    edge_crease = obj(dict(vertices=vertices, weight=weight))
    crease_list = lambda item: dict(type='array', maxItems=LIMITS['creases'], items=item)
    reference = dict(type='string', minLength=1, maxLength=LIMITS['reference_length'])
    common = dict(schema_version=dict(type='integer', const=1))
    surface = obj(dict(common, kind={'const': SURFACE}, level=dict(type='integer', minimum=1, maximum=5),
                       vertex_creases=crease_list(vertex_crease), edge_creases=crease_list(edge_crease),
                       uv_boundary={'enum': ['none', 'edge_only', 'edge_and_corner']},
                       max_output_polygons=dict(type='integer', minimum=1, maximum=LIMITS['max_output_polygons'])))
    displacement = obj(dict(common, kind={'const': DISPLACEMENT}, base_cage_ref=reference, sculpt_ref=reference,
                            space={'enum': ['tangent', 'object']}, encoding={'enum': ['float32_exr', 'uint16_png']},
                            scale=dict(type='number')))
    return {SURFACE: surface, DISPLACEMENT: displacement}


def schemas():
    """Return independent draft 2020-12 schema copies."""
    return {kind + '.schema.json': dict(deepcopy(schema),
            **{'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': kind})
            for kind, schema in _definitions().items()}


def validate_contract(value):
    """Check a request's shape and consistency, without opening its references."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(isinstance(kind, str) and kind in KINDS, 'SUBD_KIND', 'Unknown request kind.', stage=STAGE, asset='/kind')
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('SUBD_DEPENDENCY', 'Install requirements-rig.txt for validation.', stage=STAGE) from exc
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    strict = strict.redefine('number', lambda checker, item: type(item) is int or
                             (isinstance(item, float) and math.isfinite(item)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError:
        raise RigError('SUBD_SCHEMA', 'A number is outside its allowed range.', stage=STAGE) from None
    if error is not None:
        raise RigError('SUBD_SCHEMA', 'Invalid request field.', stage=STAGE,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    if kind == SURFACE:
        seen_vertices, seen_edges = set(), set()
        for i, crease in enumerate(value['vertex_creases']):
            vertex = crease['vertex']
            require(vertex not in seen_vertices, 'SUBD_DUPLICATE', 'Duplicate vertex crease.',
                    stage=STAGE, asset=f'/vertex_creases/{i}')
            seen_vertices.add(vertex)
        for i, crease in enumerate(value['edge_creases']):
            a, b = crease['vertices']
            edge = tuple(sorted((a, b)))
            require(a != b and edge not in seen_edges, 'SUBD_EDGE', 'Edge must be distinct and unique.',
                    stage=STAGE, asset=f'/edge_creases/{i}')
            seen_edges.add(edge)
    else:
        for field in ('base_cage_ref', 'sculpt_ref'):
            try:
                portable_name(value[field], profile='scene3d')
            except RigError:
                raise RigError('SUBD_REFERENCE', 'Reference must be a portable relative path.',
                               stage=STAGE, asset='/' + field) from None
    return value
