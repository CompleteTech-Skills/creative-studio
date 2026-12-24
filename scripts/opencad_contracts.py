"""Additive OpenCAD v1 contracts; importing them loads no CAD or numeric backend.

These records declare CAD sources, build receipts and measurements. Validation
checks shape, bounds and internal consistency. It never runs a CAD tool, and a
declared measurement or tool version is a claim, not evidence of execution.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
from pathlib import PurePosixPath
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import COORDINATES, DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
KINDS = {name: 'opencad-' + name for name in ('spec', 'build', 'inspection', 'tolerance-report')}
LIMITS = {**{name: MODEL3D_LIMITS[name] for name in
             ('file_bytes', 'total_bytes', 'files', 'vertices', 'triangles', 'parts', 'memory_bytes')},
          'parameters': 256, 'timeout_seconds': DEFAULT_LIMITS['timeout_seconds']}
# Target units per source unit, as conversion_matrix(unit_scale=...) expects.
UNIT_METERS = {'mm': .001, 'cm': .01, 'in': .0254, 'meter': 1.}
# The names of model3d_coordinates.BASES, repeated because that module loads NumPy.
SOURCE_BASES = ('canonical', 'right-handed-z-up', 'left-handed-y-up')
SOURCE_SUFFIXES = {'scad': ('.scad',), 'step': ('.step', '.stp'), 'iges': ('.iges', '.igs'),
                   'brep': ('.brep', '.brp'), 'fcstd': ('.fcstd',), 'recipe': ('.json',)}
ARTIFACT_SUFFIXES = {'glb': ('.glb',), 'step': ('.step', '.stp')}


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    label = dict(type='string', minLength=1, maxLength=1024,
                 pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    value_text = dict(type='string', maxLength=1024, pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]*(?![\s\S])')
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    whole = dict(type='integer', minimum=-1_000_000_000, maximum=1_000_000_000)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    nonnegative = dict(type='number', minimum=0, maximum=1e9)
    fraction = dict(type='number', minimum=0, maximum=1)
    angle = dict(type='number', minimum=0, maximum=math.pi / 2)
    boolean = dict(type='boolean')
    vector = arr(number, 3, 3)

    def count(name, minimum=0):
        return dict(type='integer', minimum=minimum, maximum=LIMITS[name])

    def parameters(values):
        # An optional leading $ admits OpenSCAD special variables such as $fn.
        return dict(type='object', propertyNames=dict(pattern=r'^\$?[A-Za-z_][A-Za-z0-9_]{0,127}(?![\s\S])'),
                    additionalProperties=values, maxProperties=LIMITS['parameters'])

    def document(name, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': KINDS[name]},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    source = obj(dict(format={'enum': list(SOURCE_SUFFIXES)}, file=ref('file')))
    dependencies = arr(ref('file'), 0, LIMITS['files'] - 1)
    coordinates = obj(dict(source_basis={'enum': list(SOURCE_BASES)}, unit={'enum': list(UNIT_METERS)},
                           target={'const': COORDINATES}))
    tessellation = _nullable(obj(dict(linear_deflection_m=positive,
        angular_deflection_rad=dict(type='number', exclusiveMinimum=0, maximum=math.pi))))
    limits = obj({name: count(name, 1) for name in LIMITS})
    tool = obj(dict(name=label, version=_nullable(label)))
    bounds = obj(dict(minimum=vector, maximum=vector))
    declared = {'oneOf': [
        obj(dict(type={'const': 'number'}, value=number, minimum=number, maximum=number)),
        obj(dict(type={'const': 'integer'}, value=whole, minimum=whole, maximum=whole)),
        obj(dict(type={'const': 'boolean'}, value=boolean)),
        obj(dict(type={'const': 'string'}, value=value_text))]}
    spec = document('spec', dict(source=source, dependencies=dependencies, coordinates=coordinates,
                                 parameters=parameters(declared), tessellation=tessellation, limits=limits))
    build = document('build', dict(
        spec=_nullable(ref('file')), source=source, dependencies=dependencies, coordinates=coordinates,
        parameters=parameters({'anyOf': [number, boolean, value_text]}), tessellation=tessellation,
        tools=arr(tool, 1, 32),
        artifacts=arr(obj(dict(format={'enum': list(ARTIFACT_SUFFIXES)}, file=ref('file'))), 1, 128),
        parts=arr(obj(dict(id=identifier, name=label, vertices=count('vertices', 1),
                           triangles=count('triangles', 1), bounds_m=bounds)), 0, LIMITS['parts']),
        limits=limits))
    edge_count = dict(type='integer', minimum=0, maximum=3 * LIMITS['triangles'])
    topology = dict(vertices=count('vertices', 1), edges=edge_count, triangles=count('triangles', 1),
                    boundary_edges=edge_count, nonmanifold_edges=edge_count, inconsistent_winding_edges=edge_count,
                    degenerate_triangles=count('triangles'), connected_components=count('vertices', 1),
                    euler_characteristic=dict(type='integer', minimum=-3 * LIMITS['triangles'],
                                              maximum=LIMITS['vertices'] + LIMITS['triangles']),
                    self_intersections=_nullable(dict(type='integer', minimum=0, maximum=2_000_000_000)),
                    watertight=boolean, two_manifold=boolean,
                    signed_volume_m3=_nullable(dict(type='number', minimum=-1e27, maximum=1e27)), bounds_m=bounds)
    inspection = document('inspection', dict(
        target=ref('file'), build=_nullable(ref('file')), tools=arr(tool, 1, 32),
        weld_tolerance_m=_nullable(nonnegative), summary=obj(topology),
        parts=arr(obj(dict(id=identifier, name=label, **topology)), 1, LIMITS['parts'])))
    status = {'enum': ['passed', 'failed', 'not-assessed']}
    checks = obj(dict(
        wall_thickness=_nullable(obj(dict(threshold_m=positive, minimum_m=_nullable(nonnegative),
            samples=dict(type='integer', minimum=0, maximum=1_000_000_000),
            violations=dict(type='integer', minimum=0, maximum=1_000_000_000), status=status))),
        overhang=_nullable(obj(dict(build_plate_normal=arr(dict(type='number', minimum=-1, maximum=1), 3, 3),
            threshold_rad=angle, maximum_area_fraction=fraction, measured_rad=_nullable(angle),
            area_fraction=_nullable(fraction), status=status))),
        clearance=_nullable(obj(dict(mate=ref('file'), threshold_m=nonnegative,
                                     minimum_m=_nullable(number), status=status)))))
    report = document('tolerance-report', dict(target=ref('file'), tools=arr(tool, 1, 32),
                                               checks=checks, status=status))
    return dict(file=file, documents={'spec': spec, 'build': build, 'inspection': inspection,
                                      'tolerance-report': report})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch OpenCAD ' + name + ' v1',
        'description': 'Structural validation only; runtime checks references, consistency and exact payloads.',
        '$defs': {'file': deepcopy(definitions['file'])}, **definitions['documents'][name]}
        for name, kind in KINDS.items()}


def file_references(value):
    """Return the payloads a structurally valid document declares, in document order."""
    kind = value['kind']
    if kind == KINDS['inspection']:
        files = [value['target'], value['build']]
    elif kind == KINDS['tolerance-report']:
        files = [value['target'], (value['checks']['clearance'] or {}).get('mate')]
    else:
        files = [value.get('spec'), value['source']['file'], *value['dependencies'],
                 *(item['file'] for item in value.get('artifacts', []))]
    files += [item['payload'] for item in value.get('extensions', [])]
    return [item for item in files if item is not None]


def _suffix(record, suffixes):
    path = record['file']['path']
    require(PurePosixPath(path).suffix.lower() in suffixes[record['format']], 'OPENCAD_FORMAT',
            'File suffix does not match its declared format.', asset=path, stage='opencad',
            expected=list(suffixes[record['format']]))


def _bounds(value):
    require(all(low <= high for low, high in zip(value['minimum'], value['maximum'])),
            'OPENCAD_BOUNDS', 'Bounds are inverted.', stage='opencad')


def _part_ids(parts):
    names = [part['id'] for part in parts]
    require(len(names) == len(set(names)), 'OPENCAD_DUPLICATE', 'Part IDs must be unique.', stage='opencad')


def _source(value):
    _suffix(value['source'], SOURCE_SUFFIXES)
    limit = value['limits']['parameters']
    require(len(value['parameters']) <= limit, 'OPENCAD_LIMIT', 'Too many parameters.', stage='opencad',
            expected=limit, observed=len(value['parameters']))


def _spec(value):
    _source(value)
    # OpenSCAD facets come from its own $fa/$fs/$fn parameters, never from a deflection.
    require((value['tessellation'] is None) == (value['source']['format'] == 'scad'), 'OPENCAD_TESSELLATION',
            'B-Rep sources need tessellation tolerances; OpenSCAD sources cannot declare them.', stage='opencad')
    for name, item in value['parameters'].items():
        require('minimum' not in item or item['minimum'] <= item['value'] <= item['maximum'],
                'OPENCAD_PARAMETER', 'Parameter value is outside its declared range.', asset=name, stage='opencad')


def _build(value):
    _source(value)
    for artifact in value['artifacts']:
        _suffix(artifact, ARTIFACT_SUFFIXES)
    outputs = [artifact['file']['path'] for artifact in value['artifacts']]
    inputs = [value['source']['file'], *value['dependencies'], *([value['spec']] if value['spec'] else [])]
    require(len(outputs) == len(set(outputs)) and not {item['path'] for item in inputs}.intersection(outputs),
            'OPENCAD_ARTIFACT',
            'Each artifact needs its own path, separate from every input.', stage='opencad')
    mesh = any(artifact['format'] == 'glb' for artifact in value['artifacts'])
    require(mesh == bool(value['parts']), 'OPENCAD_PARTS',
            'Mesh artifacts need a part inventory; builds without one cannot declare parts.', stage='opencad')
    require((value['tessellation'] is not None) == (mesh and value['source']['format'] != 'scad'),
            'OPENCAD_TESSELLATION',
            'Record tessellation tolerances exactly when a B-Rep source produced a mesh.', stage='opencad')
    _part_ids(value['parts'])
    for part in value['parts']:
        _bounds(part['bounds_m'])
    totals = {name: sum(part[name] for part in value['parts']) for name in ('vertices', 'triangles')}
    totals['parts'] = len(value['parts'])
    for name, total in totals.items():
        require(total <= value['limits'][name], 'OPENCAD_LIMIT', 'Build exceeds its declared limit: ' + name,
                stage='opencad', expected=value['limits'][name], observed=total)


def _topology(value, label):
    def check(condition, message):
        require(condition, 'OPENCAD_TOPOLOGY', message, asset=label, stage='opencad')

    check(value['euler_characteristic'] == value['vertices'] - value['edges'] + value['triangles'],
          'Euler characteristic must equal vertices - edges + triangles.')
    boundary, nonmanifold = value['boundary_edges'], value['nonmanifold_edges']
    # One, more than two, and exactly two incident triangles: no edge is in two of these groups.
    check(boundary + nonmanifold + value['inconsistent_winding_edges'] <= value['edges'] and
          value['degenerate_triangles'] <= value['triangles'] and
          value['connected_components'] <= value['vertices'], 'A defect count exceeds its element count.')
    # Every triangle has three sides. Two-sided edges account for two each, boundary edges for
    # one and nonmanifold edges for at least three. A degenerate triangle may repeat a vertex.
    spare = 3 * value['triangles'] - (2 * value['edges'] - boundary + nonmanifold)
    check(value['degenerate_triangles'] > 0 or (spare >= 0 if nonmanifold else spare == 0),
          'Triangle and edge counts cannot belong to one mesh.')
    check(value['watertight'] == (value['boundary_edges'] == 0), 'Watertight means exactly zero boundary edges.')
    # Zero nonmanifold edges is necessary only: two surfaces may still share one vertex.
    check(not value['two_manifold'] or value['nonmanifold_edges'] == 0,
          'A 2-manifold mesh cannot have nonmanifold edges.')
    check((value['signed_volume_m3'] is not None) ==
          (value['watertight'] and value['inconsistent_winding_edges'] == 0),
          'Signed volume is defined exactly for watertight, consistently wound meshes.')
    _bounds(value['bounds_m'])


def _inspection(value):
    _part_ids(value['parts'])
    summary = value['summary']
    _topology(summary, 'summary')
    for part in value['parts']:
        _topology(part, part['id'])
    require(sum(part['triangles'] for part in value['parts']) == summary['triangles'], 'OPENCAD_PARTS',
            'The part inventory must account for every triangle once.', stage='opencad')
    envelope = summary['bounds_m']
    require(all(low <= inner for part in value['parts']
                for low, inner in zip(envelope['minimum'], part['bounds_m']['minimum'])) and
            all(inner <= high for part in value['parts']
                for high, inner in zip(envelope['maximum'], part['bounds_m']['maximum'])),
            'OPENCAD_BOUNDS', 'Part bounds must lie inside the summary envelope.', stage='opencad')


def _tolerance(value):
    def check(condition, message, name):
        require(condition, 'OPENCAD_TOLERANCE', message, asset=name, stage='opencad')

    def status(measured, passed):
        return 'not-assessed' if measured is None else 'passed' if passed() else 'failed'

    expected = {}
    wall, overhang, clearance = (value['checks'][name] for name in ('wall_thickness', 'overhang', 'clearance'))
    if wall is not None:
        measured = wall['minimum_m']
        check((measured is None) == (wall['samples'] == 0) and wall['violations'] <= wall['samples'],
              'A measured thickness needs samples, and violations cannot exceed them.', 'wall_thickness')
        check((wall['violations'] > 0) == (measured is not None and measured < wall['threshold_m']),
              'Violations must agree with the minimum thickness.', 'wall_thickness')
        expected['wall_thickness'] = status(measured, lambda: measured >= wall['threshold_m'])
    if overhang is not None:
        area = overhang['area_fraction']
        check(abs(math.hypot(*overhang['build_plate_normal']) - 1) <= 1e-6,
              'The build-plate normal must be a unit vector.', 'overhang')
        check((area is None) == (overhang['measured_rad'] is None),
              'Overhang angle and area must be measured together.', 'overhang')
        check(area is None or (area > 0) == (overhang['measured_rad'] > overhang['threshold_rad']),
              'Overhang area must be above zero exactly when the angle is above the threshold.', 'overhang')
        expected['overhang'] = status(area, lambda: area <= overhang['maximum_area_fraction'])
    if clearance is not None:
        gap = clearance['minimum_m']
        # Negative clearance records interference, so it can never pass.
        expected['clearance'] = status(gap, lambda: gap >= clearance['threshold_m'])
    check(bool(expected), 'A report needs at least one check.', 'checks')
    for name, result in expected.items():
        check(value['checks'][name]['status'] == result, 'Status must follow from the measurement: ' + result, name)
    results = set(expected.values())
    overall = next((item for item in ('failed', 'not-assessed') if item in results), 'passed')
    check(value['status'] == overall, 'Overall status must follow from the checks: ' + overall, 'status')


_SEMANTICS = {'spec': _spec, 'build': _build, 'inspection': _inspection, 'tolerance-report': _tolerance}


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or run tools."""
    finite_json(value)
    name = next((name for name, kind in KINDS.items() if isinstance(value, dict) and value.get('kind') == kind), None)
    require(name is not None, 'OPENCAD_KIND', 'Expected a versioned opencad document.', stage='opencad',
            expected=list(KINDS.values()))
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('OPENCAD_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='opencad') from exc
    error = next(Draft202012Validator(schemas()[KINDS[name] + '.schema.json']).iter_errors(value), None)
    if error:
        raise RigError('OPENCAD_SCHEMA', error.message[:2048], stage='opencad',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _SEMANTICS[name](value)
    files, aliases = {}, {}
    for item in file_references(value):
        path = portable_name(item['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        require(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
                'OPENCAD_PATH', 'Paths must use Unicode NFC and must not case-collide.', asset=path, stage='opencad')
        require(files.setdefault(path, item) == item, 'OPENCAD_HASH_CONFLICT',
                'Conflicting records for the same path.', asset=path, stage='opencad')
    limits = value.get('limits', LIMITS)
    require(len(files) <= limits['files'] and sum(item['bytes'] for item in files.values()) <= limits['total_bytes']
            and all(item['bytes'] <= limits['file_bytes'] for item in files.values()),
            'OPENCAD_LIMIT', 'Declared payloads exceed the file limits.', stage='opencad')
    return value
