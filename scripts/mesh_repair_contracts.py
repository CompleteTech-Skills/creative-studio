"""Additive mesh repair v1 contracts; importing them loads no numeric backend.

A spec declares a bounded sequence of repairs. A report records what a run
measured before and after. Validation checks shape, bounds and internal
consistency. It never reads or repairs a mesh, and a declared measurement is a
claim, not evidence that an operation ran.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import math
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
KINDS = {name: 'mesh-repair-' + name for name in ('spec', 'report')}
# 512 cells per axis leaves 16 bytes for each cell within the memory ceiling.
LIMITS = dict(vertices=MODEL3D_LIMITS['vertices'], triangles=MODEL3D_LIMITS['triangles'], voxels=512**3,
              memory_bytes=MODEL3D_LIMITS['memory_bytes'], timeout_seconds=DEFAULT_LIMITS['timeout_seconds'])
# The stage of each operation; a sequence never returns to an earlier one.
STAGES = dict(fix_non_manifold=0, fill_holes=1, decimate_preserve_uv=2, voxel_remesh=2, feature_diag=3)
OPERATIONS = tuple(STAGES)
READ_ONLY = ('feature_diag',)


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
    number = dict(type='number', minimum=-1e9, maximum=1e9)
    positive = dict(type='number', exclusiveMinimum=0, maximum=1e9)
    nonnegative = dict(type='number', minimum=0, maximum=1e9)
    angle = dict(type='number', minimum=0, maximum=math.pi)
    boolean = dict(type='boolean')
    vector = arr(number, 3, 3)

    def whole(maximum, minimum=0):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    def document(name, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': KINDS[name]},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    operations = dict(
        fix_non_manifold=dict(sliver_area_m2=nonnegative, t_junction_tolerance_m=nonnegative),
        fill_holes=dict(max_loop_edges=whole(4096, 3), max_hole_area_m2=_nullable(positive),
                        crease_angle_rad=angle),
        decimate_preserve_uv=dict(target_ratio=dict(type='number', exclusiveMinimum=0, maximum=1),
                                  crease_angle_rad=angle, lock_uv_seams=boolean, lock_boundaries=boolean),
        voxel_remesh=dict(voxel_size_m=dict(positive, minimum=1e-6),
                          bounds_m=obj(dict(minimum=vector, maximum=vector)), smooth_iterations=whole(64)),
        feature_diag=dict(min_fillet_radius_m=positive, coplanar_angle_rad=_nullable(angle)))
    spec = document('spec', dict(
        operations=arr({'oneOf': [obj(dict(type={'const': name}, **operations[name])) for name in OPERATIONS]},
                       1, len(OPERATIONS)),
        limits=obj({name: whole(ceiling, 1) for name, ceiling in LIMITS.items()})))

    edges = whole(3 * LIMITS['triangles'])
    metrics = _nullable(obj(dict(
        vertices=whole(LIMITS['vertices'], 1), edges=whole(3 * LIMITS['triangles'], 1),
        triangles=whole(LIMITS['triangles'], 1),
        open_boundary_edges=edges, open_boundary_loops=_nullable(edges), non_manifold_edges=edges,
        inconsistent_winding_edges=edges, pinch_vertices=_nullable(whole(LIMITS['vertices'])),
        degenerate_triangles=whole(LIMITS['triangles']), duplicate_triangles=whole(LIMITS['triangles']),
        self_intersections=_nullable(whole(2_000_000_000)),
        euler_characteristic=whole(LIMITS['vertices'] + LIMITS['triangles'], -3 * LIMITS['triangles']),
        signed_volume_m3=_nullable(dict(type='number', minimum=-1e27, maximum=1e27)))))
    counts = dict(type='object', propertyNames=dict(pattern=r'^[a-z][a-z0-9_]{0,63}(?![\s\S])'),
                  additionalProperties=whole(2_000_000_000), maxProperties=32)
    report = document('report', dict(
        spec=_nullable(ref('file')), source=ref('file'), output=_nullable(ref('file')),
        tools=arr(obj(dict(name=label, version=_nullable(label))), 1, 32),
        weld_tolerance_m=_nullable(nonnegative),
        operations=arr(obj(dict(type={'enum': list(OPERATIONS)},
                                status={'enum': ['completed', 'failed', 'not-run']}, counts=counts)),
                       1, len(OPERATIONS)),
        before=metrics['anyOf'][0], after=metrics,
        volume_delta_m3=_nullable(dict(type='number', minimum=-2e27, maximum=2e27)),
        status={'enum': ['completed', 'failed']}))
    return dict(file=file, documents=dict(spec=spec, report=report))


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch mesh repair ' + name + ' v1',
        'description': 'Structural validation only; runtime checks sequence, grid, consistency and exact payloads.',
        '$defs': {'file': deepcopy(definitions['file'])}, **definitions['documents'][name]}
        for name, kind in KINDS.items()}


def file_references(value):
    """Return the payloads a structurally valid document declares, in document order."""
    files = [value.get('spec'), value.get('source'), value.get('output')]
    files += [item['payload'] for item in value.get('extensions', [])]
    return [item for item in files if item is not None]


def voxel_grid(bounds_m, voxel_size_m, maximum):
    """Return the cells per axis that cover the bounds, or refuse a grid above maximum.

    One empty cell on every side lets the extracted surface close. The count is
    exact, so no rounding or overflow can hide a grid that is too large.
    """
    size = Fraction(voxel_size_m)
    cells = [math.ceil((Fraction(high) - Fraction(low)) / size) + 2
             for low, high in zip(bounds_m['minimum'], bounds_m['maximum'])]
    require(math.prod(cells) <= maximum, 'MODEL3D_TOPOLOGY_LIMIT', 'Voxel grid exceeds its cell limit.',
            stage='mesh-repair', expected=maximum, observed=cells)
    return cells


def _sequence(operations):
    def check(condition, message, index):
        require(condition, 'MESH_REPAIR_SEQUENCE', message, asset=f'/operations/{index}', stage='mesh-repair')

    names = [operation['type'] for operation in operations]
    for index, name in enumerate(names):
        check(name not in names[:index], 'Each operation may appear once: ' + name, index)
        check(index == 0 or STAGES[names[index - 1]] <= STAGES[name],
              f'{name} cannot follow {names[index - 1]}.', index)
    return names


def _spec(value):
    names = _sequence(value['operations'])
    for index, operation in enumerate(value['operations']):
        if operation['type'] == 'voxel_remesh':
            bounds = operation['bounds_m']
            require(all(low <= high for low, high in zip(bounds['minimum'], bounds['maximum'])),
                    'MESH_REPAIR_BOUNDS', 'Bounds are inverted.', asset=f'/operations/{index}/bounds_m',
                    stage='mesh-repair')
            voxel_grid(bounds, operation['voxel_size_m'], value['limits']['voxels'])
        if operation['type'] == 'decimate_preserve_uv':
            require(not operation['lock_uv_seams'] or 'voxel_remesh' not in names[:index], 'MESH_REPAIR_SEQUENCE',
                    'Voxel remeshing discards UVs, so no seam is left to lock.',
                    asset=f'/operations/{index}/lock_uv_seams', stage='mesh-repair')


def _metrics(value, label):
    def check(condition, message):
        require(condition, 'MESH_REPAIR_TOPOLOGY', message, asset=label, stage='mesh-repair')

    check(value['euler_characteristic'] == value['vertices'] - value['edges'] + value['triangles'],
          'Euler characteristic must equal vertices - edges + triangles.')
    boundary, loops, nonmanifold = (value[name] for name in
                                    ('open_boundary_edges', 'open_boundary_loops', 'non_manifold_edges'))
    # One, more than two, and exactly two incident triangles: no edge is in two of these groups.
    check(boundary + nonmanifold + value['inconsistent_winding_edges'] <= value['edges'] and
          value['degenerate_triangles'] <= value['triangles'] and
          value['duplicate_triangles'] < value['triangles'] and
          (value['pinch_vertices'] or 0) <= value['vertices'], 'A defect count exceeds its element count.')
    # Every triangle has three sides. Two-sided edges account for two each, boundary edges for
    # one and nonmanifold edges for at least three. A degenerate triangle may repeat a vertex.
    exact = value['degenerate_triangles'] == 0
    spare = 3 * value['triangles'] - (2 * value['edges'] - boundary + nonmanifold)
    check(not exact or (spare >= 0 if nonmanifold else spare == 0),
          'Triangle and edge counts cannot belong to one mesh.')
    check(loops is None or ((loops == 0) == (boundary == 0) and loops * (3 if exact else 1) <= boundary),
          'Boundary loops must agree with the boundary edges.')
    check(value['signed_volume_m3'] is None or
          boundary == nonmanifold == value['inconsistent_winding_edges'] == 0,
          'Signed volume needs a closed, manifold, consistently wound mesh.')


def _report(value):
    def check(condition, code, message, name):
        require(condition, 'MESH_REPAIR_' + code, message, asset=name, stage='mesh-repair')

    names = _sequence(value['operations'])
    states = [operation['status'] for operation in value['operations']]
    done = states.count('completed')
    completed = done == len(states)
    # A run stops at its first failure, so nothing after it can have run.
    check(completed or states[done:] == ['failed'] + ['not-run'] * (len(states) - done - 1), 'STATUS',
          'Only operations after a failed one are not run.', 'operations')
    check(all(item['status'] != 'not-run' or not item['counts'] for item in value['operations']), 'STATUS',
          'An operation that did not run has no counts.', 'operations')
    check(value['status'] == ('completed' if completed else 'failed'), 'STATUS',
          'Overall status must follow from the operations.', 'status')
    before, after, output = value['before'], value['after'], value['output']
    changes = [name for name in names if name not in READ_ONLY]
    check((after is not None) == completed, 'STATUS', 'Only a completed run has metrics afterwards.', 'after')
    check((output is not None) == (completed and bool(changes)), 'OUTPUT',
          'Only a completed run that can change the mesh has an output.', 'output')
    check(output is None or output['path'] not in
          {item['path'] for item in (value['source'], value['spec']) if item is not None}, 'OUTPUT',
          'The output needs its own path, separate from every input.', 'output')
    _metrics(before, 'before')
    volumes = [before['signed_volume_m3'], None]
    if completed:
        _metrics(after, 'after')
        check(bool(changes) or after == before, 'TOPOLOGY', 'A read-only run cannot change the metrics.', 'after')
        # Never accept a repair that silently did nothing.
        check(not {'fix_non_manifold', 'fill_holes', 'voxel_remesh'}.intersection(names) or
              after['non_manifold_edges'] == 0, 'TOPOLOGY', 'A completed repair cannot leave nonmanifold edges.',
              'after')
        check('fix_non_manifold' not in names or after['pinch_vertices'] == 0, 'TOPOLOGY',
              'A completed fix_non_manifold must have measured zero pinch vertices.', 'after')
        check('voxel_remesh' not in names or after['open_boundary_edges'] == 0, 'TOPOLOGY',
              'A completed voxel_remesh cannot leave open edges.', 'after')
        volumes[1] = after['signed_volume_m3']
    delta = value['volume_delta_m3']
    check((delta is None) == (None in volumes), 'VOLUME',
          'A volume change needs a volume before and after.', 'volume_delta_m3')
    check(delta is None or abs(delta - (volumes[1] - volumes[0])) <= 1e-9 * max(map(abs, volumes)), 'VOLUME',
          'The volume change must equal the volume after minus the volume before.', 'volume_delta_m3')


_SEMANTICS = dict(spec=_spec, report=_report)


def _innermost(error):
    """Name the wrong field inside a union, when the value plainly selects one branch."""
    while error.context:
        branches = {}
        for item in error.context:
            branches.setdefault(item.schema_path[0], []).append(item)
        selected = [items for items in branches.values()
                    if not any((item.validator, *item.path) in (('type',), ('const', 'type')) for item in items)]
        if len(selected) != 1:
            break
        error = selected[0][0]
    return error


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or run repairs."""
    finite_json(value)
    name = next((name for name, kind in KINDS.items() if isinstance(value, dict) and value.get('kind') == kind), None)
    require(name is not None, 'MESH_REPAIR_KIND', 'Expected a versioned mesh repair document.', stage='mesh-repair',
            expected=list(KINDS.values()))
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('MESH_REPAIR_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='mesh-repair') from exc
    error = next(Draft202012Validator(schemas()[KINDS[name] + '.schema.json']).iter_errors(value), None)
    if error:
        error = _innermost(error)
        raise RigError('MESH_REPAIR_SCHEMA', error.message[:2048], stage='mesh-repair',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _SEMANTICS[name](value)
    files, aliases = {}, {}
    for item in file_references(value):
        path = portable_name(item['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        require(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
                'MESH_REPAIR_PATH', 'Paths must use Unicode NFC and must not case-collide.', asset=path,
                stage='mesh-repair')
        require(files.setdefault(path, item) == item, 'MESH_REPAIR_HASH_CONFLICT',
                'Conflicting records for the same path.', asset=path, stage='mesh-repair')
    require(sum(item['bytes'] for item in files.values()) <= MODEL3D_LIMITS['total_bytes'], 'MESH_REPAIR_LIMIT',
            'Declared payloads exceed the total file limit.', stage='mesh-repair')
    return value
