"""Version-1 record of one measured LOD chain; importing it loads no numeric backend.

Validation checks shape and internal consistency. It reads no files, so a valid
record alone does not prove that the named payloads exist or were measured.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

SCHEMA = 'model3d-lod.schema.json'
KIND = 'model3d-lod'
VERSION = '1.0.0'
MAX_LEVELS = 8
MAX_TRIANGLES = 500_000  # Edge collapse runs in Python; larger inputs would take many minutes.


@lru_cache(maxsize=1)
def _schema():
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    line = dict(type='string', minLength=1, maxLength=128, pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    length = dict(type='number', minimum=0, maximum=1e9)
    ratio = dict(type='number', exclusiveMinimum=0, maximum=1)
    boolean = dict(type='boolean')

    def count(maximum, minimum=0):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    edges = count(3 * MAX_TRIANGLES)
    totals = dict(vertices=count(MODEL3D_LIMITS['vertices'], 3), triangles=count(MAX_TRIANGLES, 1),
                  target_met=boolean, max_error_m=length, error_bound_m=length)
    mesh = obj(dict(mesh=line, **totals, boundary_edges=edges, nonmanifold_edges=edges,
                    inconsistent_winding_edges=edges, pinch_vertices=count(MODEL3D_LIMITS['vertices']),
                    watertight=boolean, two_manifold=boolean, open_boundary_preserved=boolean))
    level = obj(dict(level=count(MAX_LEVELS - 1), file=ref('file'), target_ratio=ratio,
                     triangle_ratio=ratio, **totals, meshes=arr(mesh, 1, 4096)))
    settings = obj(dict(crease_angle_rad=dict(type='number', minimum=0, maximum=math.pi),
                        weld_tolerance_m=dict(type='number', minimum=0, maximum=1),
                        max_error_ratio=ratio,
                        # Null for a backend that does not weight seams.
                        seam_weight={'anyOf': [dict(type='number', minimum=0, maximum=1e6), {'type': 'null'}]}))
    record = dict(schema_version={'const': 1}, kind={'const': KIND}, id=identifier, version=version,
                  # Null when the geometry was built in memory rather than read from a file.
                  source={'anyOf': [ref('file'), {'type': 'null'}]},
                  backend={'enum': ['qem', 'blender']}, tool=obj(dict(name=line, version=line)),
                  settings=settings, levels=arr(level, 2, MAX_LEVELS))
    extension = obj(dict(namespace=identifier, payload=ref('file')))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch Model3D LOD chain v1',
            'description': 'Structural validation only; runtime checks counts, measurements and paths.',
            '$defs': {'file': file}, **obj(dict(record, extensions=arr(extension, 0, 32)), list(record))}


def schemas():
    """Fresh Draft 2020-12 schema; callers cannot mutate the canonical definition."""
    from copy import deepcopy
    return {SCHEMA: deepcopy(_schema())}


def triangle_target(triangles, ratio):
    """Triangles a tier may keep; both the generator and the validator use this rule."""
    # Use the decimal ratio written to JSON, including at integer boundaries.
    return max(1, math.ceil(int(triangles) * Fraction(str(ratio))))


def validate_lods(value):
    """Validate one LOD record and return it unchanged."""
    finite_json(value)
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('MODEL3D_DEPENDENCY', 'Install requirements-rig.txt for LOD record validation.',
                       stage='lod') from exc
    error = next(Draft202012Validator(_schema()).iter_errors(value), None)
    if error:
        # Name the rule, never the offending text: a record may hold unexpected keys or local paths.
        raise RigError('MODEL3D_LOD_SCHEMA', 'LOD record breaks the schema rule: ' + str(error.validator) + '.',
                       stage='lod')

    def check(condition, message):
        require(condition, 'MODEL3D_LOD_RECORD', message, stage='lod')

    levels = value['levels']
    base = levels[0]
    check([item['level'] for item in levels] == list(range(len(levels))), 'Levels must run from 0 without gaps.')
    check(base['target_ratio'] == 1 and base['max_error_m'] == base['error_bound_m'] == 0,
          'LOD0 is the source itself: ratio 1 and no error.')
    check(all(a['target_ratio'] > b['target_ratio'] for a, b in zip(levels, levels[1:])),
          'Target ratios must decrease from one level to the next.')
    names = [item['mesh'] for item in base['meshes']]
    check(len(names) == len(set(names)), 'Mesh names must be unique within a level.')
    paths = [item['file']['path'] for item in levels]
    check(len(paths) == len(set(paths)), 'Every level needs its own file.')
    for path in [*paths, *([value['source']['path']] if value['source'] else []),
                 *(item['payload']['path'] for item in value.get('extensions', []))]:
        portable_name(path)
    previous = base
    for item in levels:
        check([part['mesh'] for part in item['meshes']] == names, 'Every level must measure the same meshes in order.')
        for name in ('vertices', 'triangles'):
            check(item[name] == sum(part[name] for part in item['meshes']),
                  'Level counts must be the sum of its meshes.')
        for name in ('max_error_m', 'error_bound_m'):
            check(item[name] == max(part[name] for part in item['meshes']),
                  'Level error must be its largest mesh error.')
        check(abs(item['triangle_ratio'] - item['triangles'] / base['triangles']) <= 1e-9,
              'Triangle ratio must follow from the triangle counts.')
        check(item['target_met'] == all(part['target_met'] for part in item['meshes']),
              'A level meets its target exactly when all its meshes do.')
        for part, source, prior in zip(item['meshes'], base['meshes'], previous['meshes']):
            check(part['triangles'] <= prior['triangles'], 'A mesh cannot gain triangles at a coarser level.')
            target = triangle_target(source['triangles'], item['target_ratio'])
            check(part['target_met'] == (part['triangles'] <= target),
                  'target_met must follow from the triangle counts.')
            check(part['max_error_m'] <= part['error_bound_m'], 'A measured error cannot exceed its bound.')
            triangles, nonmanifold = part['triangles'], part['nonmanifold_edges']
            # A triangle uses each of its three edges once. A winding
            # conflict has two uses, and a nonmanifold edge has at least three.
            remaining = 3 * triangles - part['boundary_edges'] - 2 * part['inconsistent_winding_edges'] - 3 * nonmanifold
            check(remaining >= 0 and (nonmanifold == 0 or triangles >= 3),
                  'Edge counts require more triangle uses than the mesh has.')
            check(remaining % 2 == 0 or (nonmanifold > 0 and triangles >= 4),
                  'An odd leftover edge use needs a nonmanifold edge with at least four uses.')
            check(part['watertight'] == (part['boundary_edges'] == 0), 'Watertight means exactly zero boundary edges.')
            if part['open_boundary_preserved']:
                check(part['boundary_edges'] == source['boundary_edges'],
                      'A preserved boundary must have the same edge count as the source.')
            else:
                check(item['level'] != 0, 'LOD0 must preserve its own boundary.')
                check(not (part['watertight'] and source['watertight']), 'Two empty boundaries always match.')
            check(part['two_manifold'] == (part['nonmanifold_edges'] == part['pinch_vertices'] == 0),
                  'Two-manifold means no nonmanifold edge and no pinch vertex.')
        previous = item
    return value
