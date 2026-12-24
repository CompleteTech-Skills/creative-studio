"""Version-1 record of convex collision proxies; importing it loads no numeric backend.

Validation checks shape and internal consistency. It reads no files, so a valid
record alone does not prove that the named payloads exist or enclose a source.
"""
from __future__ import annotations

from functools import lru_cache
import math

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, require

SCHEMA = 'model3d-colliders.schema.json'
KIND = 'model3d-colliders'
VERSION = '1.0.0'
PARTS = ('component', 'object', 'model')
SHAPES = ('hull', 'obb', 'aabb')
# Both limits come from physics_contracts: children of one compound, and vertices of one hull.
MAX_HULLS = 64
MAX_VERTICES = 100_000


@lru_cache(maxsize=1)
def _schema():
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    line = dict(type='string', minLength=1, maxLength=4096, pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    number = dict(type='number', minimum=-1e12, maximum=1e12)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e12)
    vector = arr(number, 3, 3)
    solid = dict(volume=positive, mass_kg=positive, center_of_mass=vector, inertia_approx=arr(vector, 3, 3))

    def count(minimum, maximum):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    collider = obj(dict(
        id=identifier, source_meshes=arr(line, 1, 4096),
        vertices=count(4, MAX_VERTICES), triangles=count(4, 2 * MAX_VERTICES), boundary_edges={'const': 0},
        **solid,
        # Null when the source surface is open, so it encloses no volume to compare with.
        source_volume={'anyOf': [positive, {'type': 'null'}]},
        thickened=dict(type='boolean'),
        max_outside_m=dict(type='number', minimum=0, maximum=1e3)))
    settings = obj(dict(parts={'enum': list(PARTS)}, shape={'enum': list(SHAPES)},
                        min_thickness_m=dict(type='number', minimum=1e-6, maximum=1),
                        density_kg_m3=dict(type='number', minimum=1e-3, maximum=1e6)))
    source = obj(dict(name=line, sha256=file['properties']['sha256'], bytes=file['properties']['bytes']))
    record = dict(schema_version={'const': 1}, kind={'const': KIND}, id=identifier, version=version,
                  # The file that was read; it is not copied. Null for geometry built in memory.
                  source={'anyOf': [source, {'type': 'null'}]},
                  tool=obj(dict(name=line, version=line)), settings=settings,
                  model=ref('file'), physics=ref('file'), hull_count=count(1, MAX_HULLS), **solid,
                  colliders=arr(collider, 1, MAX_HULLS))
    extension = obj(dict(namespace=identifier, payload=ref('file')))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch Model3D colliders v1',
            'description': 'Structural validation only; runtime checks counts, masses and paths.',
            '$defs': {'file': file}, **obj(dict(record, extensions=arr(extension, 0, 32)), list(record))}


def schemas():
    """Fresh Draft 2020-12 schema; callers cannot mutate the canonical definition."""
    from copy import deepcopy
    return {SCHEMA: deepcopy(_schema())}


def combine(parts):
    """Volume, mass, center of mass and inertia of several rigid parts, by the parallel axis rule."""
    mass = math.fsum(part['mass_kg'] for part in parts)
    center = [math.fsum(part['mass_kg'] * part['center_of_mass'][i] for part in parts) / mass for i in range(3)]
    inertia = [[0.] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            terms = []
            for part in parts:
                offset = [part['center_of_mass'][k] - center[k] for k in range(3)]
                shift = (sum(x * x for x in offset) if i == j else 0.) - offset[i] * offset[j]
                terms.append(part['inertia_approx'][i][j] + part['mass_kg'] * shift)
            inertia[i][j] = inertia[j][i] = math.fsum(terms)
    return dict(volume=math.fsum(part['volume'] for part in parts), mass_kg=mass,
                center_of_mass=center, inertia_approx=inertia)


def validate_colliders(value):
    """Validate one collider record and return it unchanged."""
    finite_json(value)
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('MODEL3D_DEPENDENCY', 'Install requirements-rig.txt for collider record validation.',
                       stage='collider') from exc
    error = next(Draft202012Validator(_schema()).iter_errors(value), None)
    # Name the rule, never the offending text: a record may hold unexpected keys or local paths.
    require(error is None, 'MODEL3D_COLLIDER_SCHEMA',
            'Collider record breaks the schema rule: ' + str(error and error.validator) + '.', stage='collider')

    def check(condition, message):
        require(condition, 'MODEL3D_COLLIDER_RECORD', message, stage='collider')

    def close(a, b, scale):
        return abs(a - b) <= 1e-9 * scale

    parts = value['colliders']
    check(value['hull_count'] == len(parts), 'hull_count must be the number of colliders.')
    check(len({part['id'] for part in parts}) == len(parts), 'Collider IDs must be unique.')
    check(value['model']['path'] != value['physics']['path'], 'The model and the physics data need their own files.')
    for part in parts:
        check(part['triangles'] == 2 * part['vertices'] - 4,
              'A closed convex surface has exactly 2V - 4 triangles.')
        check(close(part['mass_kg'], part['volume'] * value['settings']['density_kg_m3'], part['mass_kg']),
              'Mass must be volume times density.')
    total = combine(parts)
    for name in ('volume', 'mass_kg'):
        check(close(value[name], total[name], total[name]), 'Totals must be the sum of the colliders.')
    reach = max(abs(x) for part in parts for x in part['center_of_mass']) or 1
    check(all(close(a, b, reach) for a, b in zip(value['center_of_mass'], total['center_of_mass'])),
          'The center of mass must follow from the colliders.')
    trace = sum(total['inertia_approx'][i][i] for i in range(3))
    for item in [value, *parts]:
        tensor = item['inertia_approx']
        check(all(tensor[i][j] == tensor[j][i] for i in range(3) for j in range(3))
              and all(tensor[i][i] > 0 for i in range(3)),
              'An inertia tensor must be symmetric with a positive diagonal.')
    check(all(close(a, b, trace) for row, other in zip(value['inertia_approx'], total['inertia_approx'])
              for a, b in zip(row, other)), 'The total inertia must follow from the colliders.')
    return value
