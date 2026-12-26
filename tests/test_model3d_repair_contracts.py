"""Mesh repair record validation, exact payload checks and capability output."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import mesh_repair
from generate_schemas import build as generated_schemas
from mesh_repair_contracts import (KINDS, LIMITS, OPERATIONS, file_references, schemas, validate_contract,
                                   voxel_grid)
from rig_errors import RigError

PARAMETERS = dict(
    fix_non_manifold=dict(sliver_area_m2=1e-10, t_junction_tolerance_m=1e-5),
    fill_holes=dict(max_loop_edges=256, max_hole_area_m2=None, crease_angle_rad=math.radians(30)),
    decimate_preserve_uv=dict(target_ratio=.5, crease_angle_rad=math.radians(35), lock_uv_seams=True,
                              lock_boundaries=True),
    voxel_remesh=dict(voxel_size_m=.01, bounds_m=dict(minimum=[0, 0, 0], maximum=[1, 2, .5]), smooth_iterations=4),
    feature_diag=dict(min_fillet_radius_m=.0005, coplanar_angle_rad=math.radians(15)))


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def spec(*names):
    return dict(schema_version=1, kind='mesh-repair-spec', id='bracket', version='1.0.0', limits=dict(LIMITS),
                operations=[dict(type=name, **deepcopy(PARAMETERS[name])) for name in names or OPERATIONS])


def metrics(**changes):
    # A closed cube: V - E + F = 8 - 18 + 12 = 2.
    return dict(dict(vertices=8, edges=18, triangles=12, open_boundary_edges=0, open_boundary_loops=0,
                     non_manifold_edges=0, inconsistent_winding_edges=0, pinch_vertices=0, degenerate_triangles=0,
                     duplicate_triangles=0, self_intersections=None, euler_characteristic=2,
                     signed_volume_m3=1.), **changes)


# The cube without one triangle, and three triangles on one edge.
OPENED = dict(triangles=11, euler_characteristic=1, open_boundary_edges=3, open_boundary_loops=1,
              signed_volume_m3=None)
FAN = dict(vertices=5, edges=7, triangles=3, euler_characteristic=1, open_boundary_edges=6, open_boundary_loops=None,
           non_manifold_edges=1, pinch_vertices=None, signed_volume_m3=None)


def report(*names, before=OPENED, after=None, delta=None):
    return dict(schema_version=1, kind='mesh-repair-report', id='bracket', version='1.0.0',
                spec=record('repair.json'), source=record('broken.glb'), output=record('out/fixed.glb'),
                tools=[dict(name='fixture', version=None)], weld_tolerance_m=0,
                operations=[dict(type=name, status='completed', counts=dict(loops_filled=1))
                            for name in names or ('fill_holes',)],
                before=metrics(**before), after=metrics(**(after or {})), volume_delta_m3=delta, status='completed')


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
    target = value
    for key in parents:
        target = target[key]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def failed(value, index):
    """The report of a run whose operation at index failed."""
    value = dict(deepcopy(value), status='failed', after=None, output=None, volume_delta_m3=None)
    for position, operation in enumerate(value['operations']):
        if position >= index:
            operation.update(status='failed' if position == index else 'not-run', counts={})
    return value


class ContractTests(unittest.TestCase):
    def rejects(self, value, code):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        code = code if code.startswith(('RIG', 'MODEL3D')) else 'MESH_REPAIR_' + code
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        json.dumps(caught.exception.report, allow_nan=False)
        return caught.exception.report

    def test_valid_records(self):
        for value in (spec(), report(), report('fix_non_manifold', before=FAN), failed(report(*OPERATIONS), 1),
                      report('feature_diag', before={}, delta=0) | dict(output=None)):
            with self.subTest(kind=value['kind']):
                original = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, original)
        for name in OPERATIONS:
            validate_contract(spec(name))

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value in (spec(), report()):
            self.rejects(dict(value, extra=1), 'SCHEMA')
            for name in value:
                with self.subTest(kind=value['kind'], missing=name):
                    self.rejects(edit(value, name, KeyError), 'KIND' if name == 'kind' else 'SCHEMA')
        for index, operation in enumerate(spec()['operations']):
            for name in operation:
                with self.subTest(operation=operation['type'], missing=name):
                    self.rejects(edit(spec(), f'operations/{index}/{name}', KeyError), 'SCHEMA')
            self.rejects(edit(spec(), f'operations/{index}/extra', 1), 'SCHEMA')
        for side in ('before', 'after'):
            for name in metrics():
                self.rejects(edit(report(), side + '/' + name, KeyError), 'SCHEMA')
        for version in (2, True, '1', None):
            self.rejects(edit(spec(), 'schema_version', version), 'SCHEMA')
        for value in (None, [], {}, dict(kind='model3d-asset'), dict(kind=['mesh-repair-spec'])):
            self.rejects(value, 'KIND')

    def test_nonfinite_numbers_are_rejected_everywhere(self):
        for value, path in ((spec(), 'operations/0/sliver_area_m2'), (spec(), 'operations/3/voxel_size_m'),
                            (spec(), 'operations/3/bounds_m/maximum/0'), (spec(), 'limits/voxels'),
                            (report(), 'weld_tolerance_m'), (report(), 'after/signed_volume_m3'),
                            (report(), 'volume_delta_m3')):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')

    def test_operation_parameters_are_bounded_and_named_in_errors(self):
        cases = {
            'operations/0/sliver_area_m2': (-1e-12, None, '0', True, 1e10),
            'operations/0/t_junction_tolerance_m': (-1e-12, None),
            'operations/1/max_loop_edges': (2, 0, -1, 4097, 3.5, None),
            'operations/1/max_hole_area_m2': (0, -1),
            'operations/1/crease_angle_rad': (-.1, 3.2, 30),
            'operations/2/target_ratio': (0, -.5, 1.01),
            'operations/2/crease_angle_rad': (-.1, 35),
            'operations/2/lock_uv_seams': (1, None, 'yes'),
            'operations/2/lock_boundaries': (0,),
            'operations/3/voxel_size_m': (0, -.01, 9e-7, 5e-324, None),
            'operations/3/bounds_m': (None,),
            'operations/3/bounds_m/maximum': ([1, 1], [1, 1, 1, 1]),
            'operations/3/bounds_m/maximum/0': (1e10, None),
            'operations/3/smooth_iterations': (-1, 65),
            'operations/4/min_fillet_radius_m': (0, -1),
            'operations/4/coplanar_angle_rad': (-.1, 15)}
        for path, values in cases.items():
            for value in values:
                with self.subTest(path=path, value=value):
                    error = self.rejects(edit(spec(), path, value), 'SCHEMA')
                    self.assertEqual(error['asset'], '/' + path, error)

    def test_limits_are_required_and_cannot_exceed_the_ceilings(self):
        for name, ceiling in LIMITS.items():
            with self.subTest(limit=name):
                validate_contract(edit(spec('fill_holes'), 'limits/' + name, ceiling))
                for value in (ceiling + 1, 10**400, 0, -1, None, KeyError):
                    self.rejects(edit(spec(), 'limits/' + name, value), 'SCHEMA')
        self.rejects(edit(spec(), 'limits/extra', 1), 'SCHEMA')

    def test_voxel_grids_are_bounded_before_anything_is_allocated(self):
        # 100 x 200 x 50 cells, plus one empty cell on each side.
        self.assertEqual(voxel_grid(dict(minimum=[0, 0, 0], maximum=[1, 2, .5]), .01, 10**9), [102, 202, 52])
        self.assertEqual(voxel_grid(dict(minimum=[-1, 0, 0], maximum=[1, 0, .1]), .25, 10**9), [10, 2, 3])
        cells = 102 * 202 * 52
        validate_contract(edit(spec(), 'limits/voxels', cells))
        error = self.rejects(edit(spec(), 'limits/voxels', cells - 1), 'MODEL3D_TOPOLOGY_LIMIT')
        self.assertEqual((error['expected'], error['observed']), (cells - 1, [102, 202, 52]))
        # Each value is inside its own range, but the grid would need 8e45 cells.
        huge = dict(voxel_size_m=1e-6, bounds_m=dict(minimum=[-1e9] * 3, maximum=[1e9] * 3))
        self.rejects(edit(spec(), 'operations/3', dict(spec()['operations'][3], **huge)), 'MODEL3D_TOPOLOGY_LIMIT')
        # One thin axis cannot hide a long one.
        self.rejects(edit(spec(), 'operations/3/bounds_m/maximum', [1e9, 0, 0]), 'MODEL3D_TOPOLOGY_LIMIT')
        for index in range(3):
            self.rejects(edit(spec(), f'operations/3/bounds_m/minimum/{index}', 3), 'BOUNDS')

    def test_operation_sequences(self):
        fix, fill, decimate, remesh, diagnose = OPERATIONS
        for names in ((fix, fill), (fill, decimate), (fix, remesh), (decimate, remesh), (decimate, remesh, diagnose),
                      (diagnose,)):
            with self.subTest(valid=names):
                validate_contract(spec(*names))
        for names in ((fill, fix), (decimate, fix), (decimate, fill), (remesh, fix), (remesh, fill), (diagnose, fix),
                      (diagnose, remesh), (fix, fix), (fix, fill, fix), (decimate, remesh, decimate),
                      (diagnose, diagnose)):
            with self.subTest(invalid=names):
                self.assertEqual(self.rejects(spec(*names), 'SEQUENCE')['asset'],
                                 f'/operations/{len(names) - 1 if len(names) > 2 else 1}')
                self.rejects(report(*names), 'SEQUENCE')
        # A voxel remesh discards the seams that the decimation would lock.
        self.rejects(spec(remesh, decimate), 'SEQUENCE')
        validate_contract(edit(spec(remesh, decimate), 'operations/1/lock_uv_seams', False))
        for operations in ([], {}, None, [None], ['fill_holes'], [{}], [dict(type='smooth')],
                           [dict(type=['fill_holes'])], spec()['operations'] + spec()['operations'][:1]):
            with self.subTest(operations=operations):
                self.rejects(edit(spec(), 'operations', operations), 'SCHEMA')
        self.assertIn('smooth_iterations', self.rejects(
            edit(spec(remesh), 'operations/0/smooth_iterations', KeyError), 'SCHEMA')['message'])

    def test_metrics_must_describe_one_mesh(self):
        validate_contract(report(before=dict(OPENED, open_boundary_loops=None, pinch_vertices=None)))
        # A triangle that repeats a vertex has fewer than three distinct sides.
        collapsed = dict(vertices=2, edges=1, triangles=1, euler_characteristic=2, open_boundary_edges=1,
                         degenerate_triangles=1, signed_volume_m3=None)
        for before in (FAN, dict(OPENED, self_intersections=4),
                       dict(inconsistent_winding_edges=3, signed_volume_m3=None), dict(signed_volume_m3=None),
                       dict(collapsed, open_boundary_loops=1),
                       dict(duplicate_triangles=11)):
            with self.subTest(valid=before):
                validate_contract(report(before=before) if before.get('signed_volume_m3', 1) is None
                                  else report(before=before, delta=0))
        for before in (dict(euler_characteristic=1), dict(edges=100, euler_characteristic=-80),
                       dict(OPENED, open_boundary_edges=4), dict(FAN, triangles=2, euler_characteristic=0),
                       dict(FAN, triangles=1, euler_characteristic=-1),
                       dict(inconsistent_winding_edges=19, signed_volume_m3=None),
                       dict(degenerate_triangles=13), dict(duplicate_triangles=12), dict(pinch_vertices=9),
                       dict(OPENED, open_boundary_loops=0), dict(OPENED, open_boundary_loops=2),
                       dict(open_boundary_loops=1), dict(collapsed, open_boundary_loops=2),
                       dict(OPENED, signed_volume_m3=1.), dict(FAN, signed_volume_m3=1.),
                       dict(inconsistent_winding_edges=1)):
            with self.subTest(contradictory=before):
                self.assertEqual(self.rejects(report(before=before), 'TOPOLOGY')['asset'], 'before')
                after = report(before={}, after=before)
                self.assertEqual(self.rejects(after, 'TOPOLOGY')['asset'], 'after')
        for name in metrics():
            if name not in ('euler_characteristic', 'signed_volume_m3'):
                self.rejects(edit(report(), 'before/' + name, -1), 'SCHEMA')
        self.rejects(edit(report(), 'weld_tolerance_m', -1), 'SCHEMA')
        validate_contract(edit(report(), 'weld_tolerance_m', None))

    def test_metrics_accept_measured_meshes(self):
        import numpy as np
        from model3d_topology import topology_report
        from rig_models import Mesh

        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                          [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        corners = np.array([[x, y, z] for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float)

        def measure(triangles, loops):
            measured = topology_report(Mesh('cube', corners, triangles))
            edges = len({tuple(sorted(pair)) for a, b, c in triangles.tolist() for pair in ((a, b), (b, c), (c, a))})
            closed = not (measured['boundary_edges'] or measured['nonmanifold_edges'] or measured['inconsistent_edges'])
            volume = float(np.linalg.det(corners[triangles]).sum() / 6) if closed else None
            return dict(vertices=8, edges=edges, triangles=len(triangles),
                        open_boundary_edges=len(measured['boundary_edges']), open_boundary_loops=loops,
                        non_manifold_edges=len(measured['nonmanifold_edges']),
                        inconsistent_winding_edges=len(measured['inconsistent_edges']), pinch_vertices=None,
                        degenerate_triangles=len(measured['degenerate_faces']),
                        duplicate_triangles=measured['duplicate_faces'], self_intersections=None,
                        euler_characteristic=8 - edges + len(triangles), signed_volume_m3=volume)

        closed = measure(faces, 0)
        self.assertAlmostEqual(closed['signed_volume_m3'], 1)
        for triangles, loops in ((faces[2:], 1), (faces[1:], 1), (np.concatenate((faces[4:], faces[1:2])), None),
                                 (np.concatenate((faces, faces[:1])), 0),
                                 (np.concatenate((faces[:11], faces[11:, ::-1])), 0)):
            with self.subTest(triangles=len(triangles)):
                broken = measure(triangles, loops)
                self.assertIsNone(broken['signed_volume_m3'])
                validate_contract(report(before=broken, after=closed))

    def test_run_state_follows_from_the_operations(self):
        run = report(*OPERATIONS)
        validate_contract(run)
        for index in range(len(OPERATIONS)):
            stopped = failed(run, index)
            validate_contract(stopped)
            self.rejects(dict(stopped, status='completed'), 'STATUS')
            self.rejects(dict(stopped, after=metrics()), 'STATUS')
            self.rejects(dict(stopped, output=record('out/fixed.glb')), 'OUTPUT')
            # No later operation can have run, and a run cannot stop without a failure.
            self.rejects(edit(stopped, f'operations/{index}/status', 'not-run'), 'STATUS')
            if index < len(OPERATIONS) - 1:
                self.rejects(edit(stopped, f'operations/{index + 1}/status', 'completed'), 'STATUS')
                self.rejects(edit(stopped, f'operations/{index + 1}/status', 'failed'), 'STATUS')
                self.rejects(edit(stopped, f'operations/{index + 1}/counts', dict(edges_split=1)), 'STATUS')
        validate_contract(edit(failed(run, 0), 'operations/0/counts', dict(edges_split=1)))
        self.rejects(dict(run, status='failed'), 'STATUS')
        self.rejects(dict(run, after=None), 'STATUS')
        self.rejects(dict(run, output=None), 'OUTPUT')
        for path in ('broken.glb', 'repair.json'):
            self.rejects(dict(run, output=record(path)), 'OUTPUT')
        validate_contract(dict(run, spec=None))
        self.rejects(dict(run, source=None), 'SCHEMA')
        self.rejects(dict(run, tools=[]), 'SCHEMA')
        for counts in ({'Loops': 1}, {'a b': 1}, {'loops\n': 1}, {'loops': -1}, {'loops': .5}, {'loops': None},
                       {f'n{index}': 1 for index in range(33)}):
            self.rejects(edit(run, 'operations/0/counts', counts), 'SCHEMA')

    def test_completed_repairs_cannot_report_that_nothing_was_repaired(self):
        fix, fill, decimate, remesh, diagnose = OPERATIONS
        for name in (fix, fill, remesh):
            self.assertEqual(self.rejects(report(name, before=FAN, after=FAN), 'TOPOLOGY')['asset'], 'after')
        self.rejects(report(fix, after=dict(pinch_vertices=1)), 'TOPOLOGY')
        self.rejects(report(fix, after=dict(pinch_vertices=None)), 'TOPOLOGY')
        self.rejects(report(remesh, after=OPENED), 'TOPOLOGY')
        # Limits can leave holes open, and decimation repairs nothing.
        for name in (fix, fill, decimate):
            validate_contract(report(name, after=OPENED))
        validate_contract(report(decimate, before=FAN, after=FAN))
        diagnosed = dict(report(diagnose, after=OPENED), output=None)
        validate_contract(diagnosed)
        self.rejects(dict(diagnosed, output=record('out/fixed.glb')), 'OUTPUT')
        self.rejects(dict(diagnosed, after=metrics()), 'TOPOLOGY')

    def test_volume_change_follows_from_the_volumes(self):
        value = report(before=dict(signed_volume_m3=.3), after=dict(signed_volume_m3=.1), delta=.1 - .3)
        validate_contract(value)
        validate_contract(dict(value, volume_delta_m3=-.2))
        for delta in (.2, 0, -.2001, None):
            self.rejects(dict(value, volume_delta_m3=delta), 'VOLUME')
        self.rejects(report(delta=1), 'VOLUME')
        extreme = dict(before=dict(signed_volume_m3=-1e27), after=dict(signed_volume_m3=1e27))
        validate_contract(report(**extreme, delta=2e27))
        self.rejects(report(**extreme, delta=0), 'VOLUME')

    def test_unsafe_paths_and_conflicting_files_are_rejected(self):
        extended = dict(spec(), extensions=[dict(namespace='studio.notes', payload=record('notes.json'))])
        validate_contract(extended)
        self.assertEqual(file_references(extended), [record('notes.json')])
        for value, field in ((report(), 'spec'), (report(), 'source'), (report(), 'output'),
                             (extended, 'extensions/0/payload')):
            for path in ('../a.glb', '/a.glb', 'a/../b.glb', './a.glb', 'a//b.glb', 'a\\b.glb', 'C:/a.glb',
                         'a.glb:stream', 'nul.glb', 'a.glb ', 'a.glb\n', ''):
                with self.subTest(field=field, path=path):
                    self.rejects(edit(value, field + '/path', path), 'SCHEMA')
        self.rejects(dict(report(), output=record('Broken.glb')), 'PATH')
        self.rejects(dict(report(), source=record('cafe\u0301.glb')), 'PATH')
        self.rejects(dict(report(), spec=record('broken.glb', b'other')), 'HASH_CONFLICT')
        large = [dict(namespace='a', payload=dict(record(f'{index}.bin'), bytes=256 * 1024**2)) for index in range(5)]
        validate_contract(dict(spec(), extensions=large[:4]))
        self.rejects(dict(spec(), extensions=large), 'LIMIT')

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS.values()})
        for (name, schema), value in zip(schemas().items(), (spec(), report())):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(value)
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / 'records').mkdir()
        (self.root / 'out').mkdir()
        for name in ('repair.json', 'broken.glb', 'out/fixed.glb'):
            (self.root / name).write_bytes(b'fixture')
        self.manifest = self.root / 'records/report.json'
        self.write(report())

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = mesh_repair.main(list(args))
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root))
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)

    def test_validate_checks_exact_files_under_the_root(self):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root))
        self.assertEqual(status, 0, result)
        self.assertEqual((result['kind'], result['files'], result['payloads_verified'], result['geometry_inspected']),
                         ('mesh-repair-report', 3, True, False))
        (self.root / 'broken.glb').write_bytes(b'changed')
        self.rejects('MESH_REPAIR_HASH')
        (self.root / 'broken.glb').write_bytes(b'longer fixture')
        self.rejects('MESH_REPAIR_SIZE')
        (self.root / 'broken.glb').unlink()
        self.rejects('RIG_MISSING_ASSET')

    def test_validate_a_spec_beside_its_files(self):
        self.write(spec())
        status, result = self.run_cli('validate', '--file', str(self.manifest))
        self.assertEqual((status, result['kind'], result['files']), (0, 'mesh-repair-spec', 0), result)
        self.write(spec('fill_holes', 'fix_non_manifold'))
        self.rejects('MESH_REPAIR_SEQUENCE')

    def test_validate_reports_bad_records(self):
        text = json.dumps(spec())
        for bad, code in ((text.replace('0.01', 'NaN'), 'RIG_NONFINITE'),
                          (text.replace('0.01', '1e999'), 'RIG_NONFINITE'),
                          (text.replace('0.01', '-0.01'), 'MESH_REPAIR_SCHEMA'),
                          (text.replace('0.01', '0.000001'), 'MODEL3D_TOPOLOGY_LIMIT'),
                          (text.replace('0.01', '9' * 5000), 'RIG_JSON'), ('{', 'RIG_JSON'), ('', 'RIG_JSON'),
                          ('[' * 100_000, 'RIG_JSON'), (text[:-1] + ', "id": "again"}', 'RIG_JSON_DUPLICATE'),
                          ('[]', 'MESH_REPAIR_KIND')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.rejects(code)
        self.write(spec())
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(mesh_repair, 'MAX_JSON_BYTES', 100):
            self.rejects('RIG_LIMIT_JSON')
        self.manifest.unlink()
        self.rejects('RIG_MISSING_ASSET')
        status, result = self.run_cli('validate', '--file', str(self.root / 'repair.json'),
                                      '--root', str(self.root / 'records'))
        self.assertEqual((status, result['error']['code']), (2, 'MESH_REPAIR_PATH'))
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root / 'missing'))
        self.assertEqual((status, result['error']['code']), (2, 'MESH_REPAIR_ROOT'))

    def test_validate_rejects_a_symlinked_source(self):
        (self.root / 'real.glb').write_bytes(b'fixture')
        (self.root / 'broken.glb').unlink()
        try:
            (self.root / 'broken.glb').symlink_to('real.glb')
        except OSError:
            self.skipTest('symbolic links are unavailable')
        self.rejects('RIG_SYMLINK')

    def test_capabilities_claim_no_operation_and_need_no_package(self):
        # Importable stand-ins that fail when executed prove that nothing optional is loaded.
        for name in ('numpy', 'jsonschema', 'trimesh', 'manifold3d', 'bpy'):
            (self.root / (name + '.py')).write_text('raise SystemExit("imported " + __name__)\n', encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:]\nimport mesh_repair\n'
                'raise SystemExit(mesh_repair.main(["capabilities"]))\n')
        result = subprocess.run([sys.executable, '-c', code, str(self.root), str(ROOT / 'scripts')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual((0, value), self.run_cli('capabilities'))
        self.assertEqual(value['operations'], {name: dict(available=False) for name in PARAMETERS})
        self.assertEqual((value['contracts'], value['limits'], value['network_calls']),
                         (list(KINDS.values()), LIMITS, False))


if __name__ == '__main__':
    unittest.main()
