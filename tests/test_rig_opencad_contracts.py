"""OpenCAD record validation, exact payload checks and dependency-free discovery."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import opencad
from generate_schemas import build as generated_schemas
from opencad_contracts import (ARTIFACT_SUFFIXES, KINDS, LIMITS, SOURCE_BASES, SOURCE_SUFFIXES, UNIT_METERS,
                               file_references, schemas, validate_contract)
from rig_contracts import COORDINATES
from rig_errors import RigError

OPTIONAL = ('OCP', 'cadquery', 'build123d', 'manifold3d', 'trimesh', 'bpy')


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def header(name):
    return dict(schema_version=1, kind='opencad-' + name, id='bracket', version='1.0.0')


def inputs(path='bracket.step', form='step'):
    return dict(source=dict(format=form, file=record(path)), dependencies=[],
                coordinates=dict(source_basis='right-handed-z-up', unit='mm', target=dict(COORDINATES)),
                tessellation=dict(linear_deflection_m=.0001, angular_deflection_rad=.5), limits=dict(LIMITS))


def spec():
    return dict(header('spec'), **inputs(), parameters={
        'width': dict(type='number', value=20.5, minimum=1, maximum=100),
        'holes': dict(type='integer', value=4, minimum=0, maximum=12),
        'chamfered': dict(type='boolean', value=True), 'label': dict(type='string', value='A-1')})


def bounds(low=0, high=1):
    return dict(minimum=[low] * 3, maximum=[high] * 3)


def build():
    return dict(header('build'), **inputs(), spec=record('bracket.spec.json'),
                parameters={'width': 20.5, '$fn': 64, 'chamfered': True, 'label': 'A-1'},
                tools=[dict(name='fixture', version=None)],
                artifacts=[dict(format='glb', file=record('out/bracket.glb')),
                           dict(format='step', file=record('out/bracket.step'))],
                parts=[dict(id='body', name='Body', vertices=8, triangles=12, bounds_m=bounds())])


def topology(**changes):
    # A closed cube: V - E + F = 8 - 18 + 12 = 2.
    return dict(dict(vertices=8, edges=18, triangles=12, boundary_edges=0, nonmanifold_edges=0,
                     inconsistent_winding_edges=0, degenerate_triangles=0, connected_components=1,
                     self_intersections=None,
                     euler_characteristic=2, watertight=True, two_manifold=True, signed_volume_m3=1.,
                     bounds_m=bounds()), **changes)


def inspection():
    return dict(header('inspection'), target=record('bracket.glb'), build=None,
                tools=[dict(name='fixture', version='1')], weld_tolerance_m=0, summary=topology(),
                parts=[dict(id='body', name='Body', **topology())])


def report():
    return dict(header('tolerance-report'), target=record('bracket.glb'), tools=[dict(name='fixture', version='1')],
                status='passed', checks=dict(
        wall_thickness=dict(threshold_m=.0012, minimum_m=.002, samples=100, violations=0, status='passed'),
        overhang=dict(build_plate_normal=[0, 1, 0], threshold_rad=math.pi / 4, maximum_area_fraction=0,
                      measured_rad=.5, area_fraction=0, status='passed'),
        clearance=dict(mate=record('lid.glb'), threshold_m=.0002, minimum_m=.0003, status='passed')))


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


class ContractTests(unittest.TestCase):
    def rejects(self, value, code):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)

    def test_valid_records(self):
        for value in (spec(), build(), inspection(), report()):
            with self.subTest(kind=value['kind']):
                self.assertIs(validate_contract(value), value)

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value in (spec(), build(), inspection(), report()):
            self.rejects(dict(value, extra=1), 'OPENCAD_SCHEMA')
            for name in value:
                with self.subTest(kind=value['kind'], missing=name):
                    self.rejects(edit(value, name, KeyError),
                                 'OPENCAD_KIND' if name == 'kind' else 'OPENCAD_SCHEMA')
        self.rejects(edit(spec(), 'schema_version', 2), 'OPENCAD_SCHEMA')
        self.rejects(edit(spec(), 'schema_version', True), 'OPENCAD_SCHEMA')
        for value in (None, [], {}, dict(kind='model3d-asset')):
            self.rejects(value, 'OPENCAD_KIND')

    def test_nonfinite_numbers_are_rejected_everywhere(self):
        for value, path in ((spec(), 'parameters/width/value'), (spec(), 'tessellation/linear_deflection_m'),
                            (build(), 'parameters/width'), (build(), 'parts/0/bounds_m/maximum/0'),
                            (inspection(), 'summary/signed_volume_m3'), (report(), 'checks/clearance/minimum_m')):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')

    def test_unsafe_paths_are_rejected_in_every_file_field(self):
        fields = ((spec(), 'source/file'), (build(), 'spec'), (build(), 'artifacts/0/file'),
                  (inspection(), 'target'), (report(), 'checks/clearance/mate'))
        for value, field in fields:
            for path in ('../a.step', '/a.step', 'a/../b.step', './a.step', 'a//b.step', 'a\\b.step',
                         'C:/a.step', 'a.step:stream', 'nul.step', 'a.step ', 'a.step\n', ''):
                with self.subTest(field=field, path=path):
                    self.rejects(edit(value, field + '/path', path), 'OPENCAD_SCHEMA')
        dependencies = [record('part/A.scad'), record('part/a.scad')]
        self.rejects(edit(spec(), 'dependencies', dependencies), 'OPENCAD_PATH')
        self.rejects(edit(spec(), 'dependencies', [record('cafe\u0301.scad')]), 'OPENCAD_PATH')
        self.rejects(edit(spec(), 'dependencies', [record('bracket.step', b'other')]), 'OPENCAD_HASH_CONFLICT')

    def test_limits(self):
        for name, ceiling in LIMITS.items():
            with self.subTest(limit=name):
                validate_contract(edit(spec(), 'limits/' + name, ceiling))
                self.rejects(edit(spec(), 'limits/' + name, ceiling + 1), 'OPENCAD_SCHEMA')
                self.rejects(edit(spec(), 'limits/' + name, 0), 'OPENCAD_SCHEMA')
        self.rejects(edit(spec(), 'source/file/bytes', LIMITS['file_bytes'] + 1), 'OPENCAD_SCHEMA')
        many = {'p' + str(index): 1 for index in range(LIMITS['parameters'] + 1)}
        self.rejects(edit(build(), 'parameters', many), 'OPENCAD_SCHEMA')
        for value, name, limit in ((spec(), 'parameters', 3), (build(), 'parameters', 3), (build(), 'files', 3),
                                   (build(), 'file_bytes', 6), (build(), 'total_bytes', 27),
                                   (build(), 'vertices', 7), (build(), 'triangles', 11)):
            with self.subTest(kind=value['kind'], limit=name):
                validate_contract(edit(value, 'limits/' + name, limit + 1))
                self.rejects(edit(value, 'limits/' + name, limit), 'OPENCAD_LIMIT')
        parts = [dict(build()['parts'][0], id=name) for name in ('a', 'b')]
        self.rejects(edit(edit(build(), 'parts', parts), 'limits/parts', 1), 'OPENCAD_LIMIT')

    def test_parameters_are_typed_and_bounded(self):
        for value in (0, 101):
            self.rejects(edit(spec(), 'parameters/width/value', value), 'OPENCAD_PARAMETER')
        for path, value in (('parameters/width/value', True), ('parameters/width/value', '20'),
                            ('parameters/holes/value', 1.5), ('parameters/width/maximum', KeyError),
                            ('parameters/label/value', 'x' * 1025), ('parameters/label/value', 'a\nb'),
                            ('parameters/a;b', dict(type='boolean', value=True)),
                            ('parameters/a\n', dict(type='boolean', value=True))):
            with self.subTest(path=path, value=value):
                self.rejects(edit(spec(), path, value), 'OPENCAD_SCHEMA')
        self.rejects(edit(build(), 'parameters/width', [1]), 'OPENCAD_SCHEMA')

    def test_extensions_are_optional_checked_payloads(self):
        for value in (spec(), build(), inspection(), report()):
            with self.subTest(kind=value['kind']):
                extended = dict(value, extensions=[dict(namespace='studio.notes', payload=record('notes.json'))])
                validate_contract(extended)
                self.assertEqual(file_references(extended), [*file_references(value), record('notes.json')])
                self.rejects(edit(extended, 'extensions/0/payload/path', '../notes.json'), 'OPENCAD_SCHEMA')

    def test_formats_and_tessellation(self):
        for form, suffixes in SOURCE_SUFFIXES.items():
            for suffix in suffixes:
                value = dict(spec(), source=dict(format=form, file=record('Part' + suffix.upper())))
                if form == 'scad':
                    self.rejects(value, 'OPENCAD_TESSELLATION')
                    value['tessellation'] = None
                validate_contract(value)
                self.rejects(edit(value, 'source/file/path', 'part.txt'), 'OPENCAD_FORMAT')
        self.rejects(edit(spec(), 'tessellation', None), 'OPENCAD_TESSELLATION')
        self.rejects(edit(build(), 'tessellation', None), 'OPENCAD_TESSELLATION')
        self.assertEqual(set(ARTIFACT_SUFFIXES), {'glb', 'step'})
        self.rejects(edit(build(), 'artifacts/0/file/path', 'out/bracket.obj'), 'OPENCAD_FORMAT')
        exact = dict(build(), artifacts=build()['artifacts'][1:], parts=[])
        self.rejects(exact, 'OPENCAD_TESSELLATION')
        validate_contract(dict(exact, tessellation=None))

    def test_build_outputs_and_parts(self):
        self.rejects(edit(build(), 'artifacts/1/file', record('bracket.step')), 'OPENCAD_ARTIFACT')
        library = edit(build(), 'dependencies', [record('library.step')])
        self.rejects(edit(library, 'artifacts/1/file', record('library.step')), 'OPENCAD_ARTIFACT')
        self.rejects(edit(build(), 'spec', record('out/bracket.glb')), 'OPENCAD_ARTIFACT')
        validate_contract(edit(build(), 'spec', None))
        self.rejects(edit(build(), 'artifacts/1', build()['artifacts'][0]), 'OPENCAD_ARTIFACT')
        self.rejects(edit(build(), 'artifacts', []), 'OPENCAD_SCHEMA')
        self.rejects(edit(build(), 'parts', []), 'OPENCAD_PARTS')
        self.rejects(edit(build(), 'parts', build()['parts'] * 2), 'OPENCAD_DUPLICATE')
        self.rejects(edit(build(), 'parts/0/bounds_m', bounds(1, 0)), 'OPENCAD_BOUNDS')

    def test_coordinates_match_the_existing_conversion(self):
        from model3d_coordinates import BASES, conversion_matrix
        self.assertEqual(set(SOURCE_BASES), set(BASES))
        self.assertEqual(UNIT_METERS, {'mm': .001, 'cm': .01, 'in': .0254, 'meter': 1})
        matrix = conversion_matrix(source_basis='right-handed-z-up', unit_scale=UNIT_METERS['mm'])
        # CAD up (+Z) becomes +Y, CAD front (-Y) becomes +Z, and 1000 mm becomes 1 m.
        self.assertEqual((matrix @ [0, 0, 1000, 1]).tolist(), [0, 1, 0, 1])
        self.assertEqual((matrix @ [0, -1000, 0, 1]).tolist(), [0, 0, 1, 1])
        self.rejects(edit(spec(), 'coordinates/target/up', '+Z'), 'OPENCAD_SCHEMA')
        self.rejects(edit(spec(), 'coordinates/unit', 'ft'), 'OPENCAD_SCHEMA')

    def test_inspection_claims_must_agree(self):
        cases = (dict(euler_characteristic=1), dict(watertight=False), dict(boundary_edges=1),
                 dict(nonmanifold_edges=1), dict(signed_volume_m3=None), dict(inconsistent_winding_edges=1),
                 dict(degenerate_triangles=13), dict(connected_components=9),
                 dict(boundary_edges=19, watertight=False, signed_volume_m3=None))
        for changes in cases:
            for path in ('summary', 'parts/0'):
                with self.subTest(path=path, changes=changes):
                    value = inspection()
                    base = value['summary'] if path == 'summary' else value['parts'][0]
                    self.rejects(edit(value, path, dict(base, **changes)), 'OPENCAD_TOPOLOGY')
        # Removing one triangle from the cube opens three boundary edges.
        opened = dict(triangles=11, euler_characteristic=1, boundary_edges=3, watertight=False, signed_volume_m3=None)
        # Three triangles on one edge: seven edges, six of them on the boundary.
        fan = dict(vertices=5, edges=7, triangles=3, euler_characteristic=1, boundary_edges=6, nonmanifold_edges=1,
                   watertight=False, two_manifold=False, signed_volume_m3=None)
        # A triangle that repeats a vertex has fewer than three distinct sides.
        collapsed = dict(vertices=2, edges=1, triangles=1, euler_characteristic=2, boundary_edges=1,
                         degenerate_triangles=1, watertight=False, signed_volume_m3=None)
        for changes in (opened, fan, collapsed, dict(inconsistent_winding_edges=3, signed_volume_m3=None),
                        dict(two_manifold=False), dict(signed_volume_m3=-1.), dict(self_intersections=0),
                        dict(self_intersections=4)):
            with self.subTest(valid=changes):
                value = edit(inspection(), 'summary', topology(**changes))
                value['parts'][0].update(topology(**changes))
                validate_contract(value)
        for changes in (dict(edges=100, euler_characteristic=-80), dict(opened, boundary_edges=4),
                        dict(fan, triangles=2, euler_characteristic=0),
                        dict(opened, watertight=True, signed_volume_m3=1.), dict(fan, two_manifold=True),
                        dict(degenerate_triangles=1, boundary_edges=10, nonmanifold_edges=9, watertight=False,
                             two_manifold=False, signed_volume_m3=None)):
            with self.subTest(contradictory=changes):
                self.rejects(edit(inspection(), 'summary', topology(**changes)), 'OPENCAD_TOPOLOGY')
        for tolerance in (None, 0, 1e-6):
            validate_contract(edit(inspection(), 'weld_tolerance_m', tolerance))
        for path, value in (('weld_tolerance_m', -1), ('summary/self_intersections', KeyError)):
            self.rejects(edit(inspection(), path, value), 'OPENCAD_SCHEMA')
        larger = topology(vertices=9, edges=21, triangles=14)
        self.rejects(edit(inspection(), 'summary', larger), 'OPENCAD_PARTS')
        self.rejects(edit(inspection(), 'parts', inspection()['parts'] * 2), 'OPENCAD_DUPLICATE')
        for box in (bounds(-1, 1), bounds(0, 2), bounds(1, 0)):
            self.rejects(edit(inspection(), 'parts/0/bounds_m', box), 'OPENCAD_BOUNDS')

    def test_tolerance_status_follows_from_measurements(self):
        thin = dict(threshold_m=.0012, minimum_m=.0004, samples=100, violations=7, status='failed')
        steep = dict(report()['checks']['overhang'], measured_rad=math.radians(60), area_fraction=.2, status='failed')
        overlap = dict(report()['checks']['clearance'], minimum_m=-.0001, status='failed')
        for name, failed in (('wall_thickness', thin), ('overhang', steep), ('clearance', overlap)):
            with self.subTest(check=name):
                value = edit(report(), 'checks/' + name, failed)
                self.rejects(value, 'OPENCAD_TOLERANCE')
                validate_contract(dict(value, status='failed'))
                self.rejects(edit(dict(value, status='failed'), 'checks/' + name + '/status', 'passed'),
                             'OPENCAD_TOLERANCE')
        # A measurement exactly at its threshold passes.
        validate_contract(edit(report(), 'checks/wall_thickness/minimum_m', .0012))
        validate_contract(edit(report(), 'checks/clearance/minimum_m', .0002))
        unknown = edit(report(), 'checks/clearance', dict(report()['checks']['clearance'], minimum_m=None,
                                                          status='not-assessed'))
        self.rejects(unknown, 'OPENCAD_TOLERANCE')
        validate_contract(dict(unknown, status='not-assessed'))
        for path, value in (('wall_thickness/samples', 0), ('wall_thickness/violations', 1),
                            ('overhang/build_plate_normal', [0, 1, 1]), ('overhang/measured_rad', None),
                            ('overhang/area_fraction', .1), ('overhang/measured_rad', 1.4)):
            with self.subTest(path=path):
                self.rejects(edit(report(), 'checks/' + path, value), 'OPENCAD_TOLERANCE')
        for name, value in (('wall_thickness', dict(thin, violations=101)),
                            ('overhang', dict(steep, measured_rad=.5))):
            with self.subTest(contradiction=name):
                self.rejects(dict(edit(report(), 'checks/' + name, value), status='failed'), 'OPENCAD_TOLERANCE')
        self.rejects(edit(report(), 'checks', dict.fromkeys(report()['checks'])), 'OPENCAD_TOLERANCE')

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS.values()})
        for (name, schema), value in zip(schemas().items(), (spec(), build(), inspection(), report())):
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
        (self.root / 'cad').mkdir()
        (self.root / 'bracket.step').write_bytes(b'fixture')
        self.manifest = self.root / 'cad/spec.json'
        self.write(spec())

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = opencad.main(list(args))
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code, *extra):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root), *extra)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)

    def test_validate_checks_exact_files_under_the_root(self):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root))
        self.assertEqual(status, 0, result)
        self.assertEqual((result['kind'], result['files'], result['payloads_verified'], result['geometry_inspected']),
                         ('opencad-spec', 1, True, False))
        # Without --root, paths are relative to the manifest's own directory.
        status, result = self.run_cli('validate', '--file', str(self.manifest))
        self.assertEqual((status, result['error']['code']), (2, 'RIG_MISSING_ASSET'))
        (self.root / 'bracket.step').write_bytes(b'changed')
        self.rejects('OPENCAD_HASH')
        (self.root / 'bracket.step').write_bytes(b'longer fixture')
        self.rejects('OPENCAD_SIZE')
        (self.root / 'bracket.step').unlink()
        self.rejects('RIG_MISSING_ASSET')

    def test_validate_reports_bad_manifests(self):
        self.write(json.dumps(spec()).replace('20.5', 'NaN'))
        self.rejects('RIG_NONFINITE')
        self.write(json.dumps(spec()).replace('20.5', '1e999'))
        self.rejects('RIG_NONFINITE')
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(opencad, 'MAX_JSON_BYTES', 100):
            self.rejects('RIG_LIMIT_JSON')
        self.write('{')
        self.rejects('RIG_JSON')
        self.write(edit(spec(), 'source/file/path', '../bracket.step'))
        self.rejects('OPENCAD_SCHEMA')
        status, result = self.run_cli('validate', '--file', str(self.root / 'bracket.step'),
                                      '--root', str(self.root / 'cad'))
        self.assertEqual((status, result['error']['code']), (2, 'OPENCAD_PATH'))
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root / 'missing'))
        self.assertEqual((status, result['error']['code']), (2, 'OPENCAD_ROOT'))

    def test_validate_rejects_a_symlinked_source(self):
        (self.root / 'real.step').write_bytes(b'fixture')
        (self.root / 'bracket.step').unlink()
        try:
            (self.root / 'bracket.step').symlink_to('real.step')
        except OSError:
            self.skipTest('symbolic links are unavailable')
        self.rejects('RIG_SYMLINK')

    def test_capabilities_have_one_shape_with_or_without_optional_tools(self):
        def snapshot(present):
            with mock.patch.dict(os.environ), \
                    mock.patch.object(opencad.shutil, 'which', lambda name: '/private/' + name if present else None), \
                    mock.patch.object(opencad.importlib.util, 'find_spec', lambda name: mock.Mock(origin='fixture') if present else None), \
                    mock.patch.object(opencad, '_version', lambda names: '1.2.3' if present else None):
                os.environ.pop('HATCH_BLENDER', None)
                first, second = self.run_cli('capabilities'), self.run_cli('capabilities')
            self.assertEqual(first, second)
            self.assertEqual(first[0], 0)
            return first[1]

        absent, installed = snapshot(False), snapshot(True)
        self.assertEqual(set(absent['executables']), {'openscad', 'freecadcmd', 'blender'})
        self.assertEqual(set(absent['packages']), {'cadquery', 'build123d', 'OCP', 'manifold3d', 'trimesh'})
        self.assertFalse(any(item['available'] for item in absent['executables'].values()))
        self.assertFalse(any(item['installed'] for item in absent['packages'].values()))
        self.assertTrue(all(item['available'] for item in installed['executables'].values()))
        self.assertTrue(all(item == dict(installed=True, version='1.2.3') for item in installed['packages'].values()))
        self.assertNotIn('/private/', json.dumps(installed))
        for result in (absent, installed):
            self.assertEqual(result['schema_version'], 1)
            self.assertIs(result['network_calls'], False)
            for changing in ('executables', 'packages'):
                result.pop(changing)
        self.assertEqual(absent, installed)
        self.assertTrue(absent['implemented'] and absent['not_implemented'])
        self.assertFalse(set(absent['implemented']) & set(absent['not_implemented']))

    def test_configured_blender_must_be_a_file(self):
        with mock.patch.object(opencad.shutil, 'which', lambda name: name):
            for value, available in ((str(self.manifest), True), ('blender', False), (str(self.root), False)):
                with self.subTest(value=value), mock.patch.dict(os.environ, HATCH_BLENDER=value):
                    self.assertIs(opencad.capabilities()['executables']['blender']['available'], available)

    def test_a_leftover_directory_is_not_an_installed_package(self):
        (self.root / 'trimesh/__pycache__').mkdir(parents=True)
        with mock.patch.object(sys, 'path', [str(self.root)]), mock.patch.object(opencad, '_version', lambda _: None):
            self.assertFalse(opencad.capabilities()['packages']['trimesh']['installed'])
        # A real namespace package has distribution metadata.
        with mock.patch.object(sys, 'path', [str(self.root)]), mock.patch.object(opencad, '_version', lambda _: '1'):
            self.assertTrue(opencad.capabilities()['packages']['trimesh']['installed'])

    def test_discovery_never_imports_an_optional_package(self):
        # Importable stand-ins that fail when executed prove that discovery only finds them.
        for name in (*OPTIONAL, 'numpy', 'jsonschema'):
            (self.root / (name + '.py')).write_text('raise SystemExit("imported " + __name__)\n', encoding='utf-8')
        code = ('import json, sys\n'
                'sys.path[:0] = sys.argv[1:]\n'
                'import opencad_contracts, opencad\n'
                'result = opencad.capabilities()\n'
                'print(json.dumps([[n for n in result["packages"] if result["packages"][n]["installed"]],\n'
                f'                  [n for n in {(*OPTIONAL, "numpy", "jsonschema")!r} if n in sys.modules]]))\n')
        result = subprocess.run([sys.executable, '-c', code, str(self.root), str(ROOT / 'scripts')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout),
                         [['cadquery', 'build123d', 'OCP', 'manifold3d', 'trimesh'], []])


if __name__ == '__main__':
    unittest.main()
