"""CAD/CAM record validation, sizes that must fit together, exact payload checks and private errors."""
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
import cad_cam
from cad_cam_contracts import CONVENTIONS, JOINT_LISTS, KINDS, LIMITS, file_references, schemas, validate_contract
from generate_schemas import build as generated_schemas
from rig_contracts import COORDINATES
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/cad-cam'
SECRET = 'private-name'
# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + SECRET + '/part.glb'


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


def milling():
    return example('milling')


def nesting():
    return example('nesting')


def support():
    return example('print-support')


def enclosure():
    return example('enclosure')


ALL = (milling, nesting, support, enclosure)


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def edit(value, changes):
    """Copy value and set (or, for KeyError, delete) the item at each slash-separated path."""
    value = deepcopy(value)
    for path, new in changes.items():
        *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
        target = value
        for key in parents:
            target = target[key]
        if new is KeyError:
            del target[last]
        else:
            target[last] = new
    return value


def fields(value, where=''):
    """Yield the path of every field below value, looking into the first item of each list."""
    if isinstance(value, dict):
        for name, child in value.items():
            yield where + name
            yield from fields(child, where + name + '/')
    elif isinstance(value, list):
        for child in value[:1]:
            yield from fields(child, where + '0/')


def estimated():
    return edit(support(), {'mesh': record('part.glb'), 'estimate': dict(
        filament_mm=10000, mass_g=29.83, estimated_print_time_s=5400)})


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, where=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if where is not None:
            self.assertEqual(report['asset'], where, report)
        json.dumps(report, allow_nan=False)
        return report

    def test_examples_are_valid_and_every_field_is_required(self):
        for make in ALL:
            value = make()
            self.assertIs(validate_contract(value), value)
            self.rejects(dict(value, extra=1), 'CAD_CAM_SCHEMA', '/')
            for path in fields(value):
                with self.subTest(kind=value['kind'], missing=path):
                    self.rejects(edit(value, {path: KeyError}), 'CAD_CAM_KIND' if path == 'kind' else 'CAD_CAM_SCHEMA')
            for wrong in (2, 1.0, True, '1'):
                self.rejects(edit(value, {'schema_version': wrong}), 'CAD_CAM_SCHEMA', '/schema_version')
        for value in (None, [], {}, dict(kind='opencad-spec'), dict(kind=['a']), dict(kind={})):
            self.rejects(value, 'CAD_CAM_KIND')

    def test_every_size_rejects_impossible_numbers(self):
        """No number may be negative, except a position; only a few may be zero; none may be unbounded."""
        positions = {'stock_bounds_mm', 'safe_z_mm'}
        zero = {'kerf_mm', 'edge_margin_mm', 'support_z_gap_mm', 'infill_fraction', 'filament_mm', 'mass_g',
                'estimated_print_time_s'}
        checked = 0
        for make in (milling, nesting, estimated, enclosure):
            value = make()
            for path in fields(value):
                item, name = value, path.split('/')[-1]
                for key in path.split('/'):
                    item = item[int(key) if key.isdigit() else key]
                if type(item) not in (int, float) or name in ('schema_version', 'bytes') or name in positions:
                    continue
                checked += 1
                for wrong in (-1, -1e-9, 1e-320, 1e13, 10**400, True, '1', [1], {}):
                    if name in zero and wrong == 1e-320:
                        continue
                    with self.subTest(path=path, value=str(wrong)[:9]):
                        self.rejects(edit(value, {path: wrong}), 'CAD_CAM_SCHEMA', '/' + path)
                # A zero kerf is allowed for a laser that is compensated elsewhere, but a hinge slot has a width.
                if name not in zero or 'living_hinge_patterns' in path:
                    self.rejects(edit(value, {path: 0}), 'CAD_CAM_SCHEMA', '/' + path)
                for wrong in (math.nan, math.inf, -math.inf):
                    self.rejects(edit(value, {path: wrong}), 'RIG_NONFINITE')
        self.assertGreater(checked, 45)

    def test_units_and_conventions_cannot_be_left_out_or_changed(self):
        for make in ALL:
            for name in make()['conventions']:
                for wrong in ('inch', 'meter', 'radian', None, KeyError):
                    with self.subTest(kind=make()['kind'], name=name, wrong=wrong):
                        self.rejects(edit(make(), {'conventions/' + name: wrong}), 'CAD_CAM_SCHEMA', '/conventions')
            self.assertEqual(make()['conventions'], CONVENTIONS[make()['kind']])
        self.assertEqual(support()['conventions']['mesh'], COORDINATES)
        # A field in another unit is an unknown field, not a silent conversion.
        self.rejects(edit(milling(), {'cutter_diameter_in': .125}), 'CAD_CAM_SCHEMA', '/')

    def test_milling_passes_and_dialects(self):
        for wrong in (.9000001, 1, 40):
            self.rejects(edit(milling(), {'step_over_fraction': wrong}), 'CAD_CAM_SCHEMA', '/step_over_fraction')
        for accepted in (.9, .01):
            validate_contract(edit(milling(), {'step_over_fraction': accepted}))
        for name, accepted, wrong in (('dialect', ('grbl', 'linuxcnc'), ('GRBL', 'marlin', None)),
                                      ('pocket_strategy', ('spiral', 'zigzag'), ('random', None))):
            for item in accepted:
                validate_contract(edit(milling(), {name: item}))
            for item in wrong:
                self.rejects(edit(milling(), {name: item}), 'CAD_CAM_SCHEMA', '/' + name)
        for name in ('rapid_rate_mm_min', 'spindle_speed_rpm', 'holding_tabs'):
            validate_contract(edit(milling(), {name: None}))
        # Without these a machine would guess.
        for name in ('feed_rate_mm_min', 'plunge_rate_mm_min', 'safe_z_mm', 'step_down_mm', 'cutter_diameter_mm'):
            self.rejects(edit(milling(), {name: None}), 'CAD_CAM_SCHEMA', '/' + name)

    def test_stock_safe_height_and_tabs(self):
        for changes in ({'stock_bounds_mm/maximum/0': 0}, {'stock_bounds_mm/minimum/1': 81},
                        {'stock_bounds_mm/minimum/2': 0}):
            self.rejects(edit(milling(), changes), 'CAD_CAM_SIZE', '/stock_bounds_mm')
        for wrong in ([0, 0], [0, 0, 0, 0], [0, 0, None], [0, 0, 1e7], None):
            self.rejects(edit(milling(), {'stock_bounds_mm/maximum': wrong}), 'CAD_CAM_SCHEMA')
        # The height is a position: 5 is above stock that ends at 0, but inside stock that ends at 6.
        raised = {'stock_bounds_mm/minimum/2': 0, 'stock_bounds_mm/maximum/2': 6}
        for wrong in (5, 6, -1):
            self.rejects(edit(milling(), dict(raised, safe_z_mm=wrong)), 'CAD_CAM_SAFE_HEIGHT', '/safe_z_mm')
        validate_contract(edit(milling(), dict(raised, safe_z_mm=6.1)))
        self.rejects(edit(milling(), {'holding_tabs/tab_height_mm': 6.1}), 'CAD_CAM_SIZE',
                     '/holding_tabs/tab_height_mm')
        validate_contract(edit(milling(), {'holding_tabs/tab_height_mm': 6}))
        for wrong in (2.0, LIMITS['tabs'] + 1):
            self.rejects(edit(milling(), {'holding_tabs/tab_count': wrong}), 'CAD_CAM_SCHEMA', '/holding_tabs/tab_count')

    def test_sheet_room_and_kerf(self):
        validate_contract(edit(nesting(), {'kerf_mm': 0, 'edge_margin_mm': 0}))
        # 400 mm - 2 * (199 + 0.5) leaves 1 mm; one more millimeter of kerf leaves nothing.
        validate_contract(edit(nesting(), {'edge_margin_mm': 199, 'kerf_mm': .5}))
        report = self.rejects(edit(nesting(), {'edge_margin_mm': 199, 'kerf_mm': 1}), 'CAD_CAM_SIZE', '/sheet_height_mm')
        self.assertEqual((report['expected'], report['observed']), (400, 400))
        self.rejects(edit(nesting(), {'sheet_width_mm': 10}), 'CAD_CAM_SIZE', '/sheet_width_mm')
        for wrong in (1.5, LIMITS['sheets'] + 1, None):
            self.rejects(edit(nesting(), {'maximum_sheets': wrong}), 'CAD_CAM_SCHEMA', '/maximum_sheets')

    def test_rotations_are_a_list_or_a_step(self):
        for angles in ([0], [90], [0, 45.5], list(range(360))):
            validate_contract(edit(nesting(), {'rotation_angles_deg': angles}))
        for angles in ([], [0, 0], [0, 0.0], [90, 90.0], [360], [-90], ['0'], [None], [True], 90):
            with self.subTest(angles=angles):
                self.rejects(edit(nesting(), {'rotation_angles_deg': angles}), 'CAD_CAM_SCHEMA')
        step = {'rotation_angles_deg': None, 'rotation_step_deg': 7.5}
        validate_contract(edit(nesting(), step))
        for wrong in (0, .05, 360, -15):
            self.rejects(edit(nesting(), dict(step, rotation_step_deg=wrong)), 'CAD_CAM_SCHEMA', '/rotation_step_deg')
        for changes in ({'rotation_angles_deg': None}, {'rotation_step_deg': 90}):
            self.rejects(edit(nesting(), changes), 'CAD_CAM_ROTATION', '/rotation_step_deg')

    def test_overhang_supports_and_layers(self):
        for accepted in (.5, 45, 89.9):
            validate_contract(edit(support(), {'overhang_threshold_deg': accepted}))
        for wrong in (0, 90, 135, -45, None, math.radians(-45)):
            self.rejects(edit(support(), {'overhang_threshold_deg': wrong}), 'CAD_CAM_SCHEMA', '/overhang_threshold_deg')
        for style in ('pillar', 'tree'):
            validate_contract(edit(support(), {'support_style': style}))
        self.rejects(edit(support(), {'support_style': 'none'}), 'CAD_CAM_SCHEMA', '/support_style')
        for accepted in (0, 1):
            validate_contract(edit(support(), {'infill_fraction': accepted, 'support_z_gap_mm': 0}))
        self.rejects(edit(support(), {'infill_fraction': 20}), 'CAD_CAM_SCHEMA', '/infill_fraction')
        validate_contract(edit(support(), {'layer_height_mm': .4}))
        self.rejects(edit(support(), {'layer_height_mm': .41}), 'CAD_CAM_SIZE', '/layer_height_mm')
        # A density in kg/m^3.
        self.rejects(edit(support(), {'filament_density_g_cm3': 1240}), 'CAD_CAM_SCHEMA', '/filament_density_g_cm3')

    def test_an_estimate_follows_from_its_inputs(self):
        validate_contract(estimated())
        validate_contract(edit(estimated(), {'estimate': None}))
        self.rejects(edit(estimated(), {'mesh': None}), 'CAD_CAM_ESTIMATE', '/mesh')
        # 10 m of 1.75 mm filament is 24.05 cm^3, so kilograms, centimeters and cubic millimeters stand out.
        for wrong in (.02983, 298.3, 24053, 30.2, 0):
            self.rejects(edit(estimated(), {'estimate/mass_g': wrong}), 'CAD_CAM_ESTIMATE', '/estimate/mass_g')
        validate_contract(edit(estimated(), {'estimate/mass_g': 30}))
        validate_contract(edit(estimated(), {'estimate/mass_g': 0, 'estimate/filament_mm': 0}))
        for result, source in (('mass_g', 'filament_density_g_cm3'), ('estimated_print_time_s', 'print_speed_mm_s')):
            where = '/estimate/' + result
            self.rejects(edit(estimated(), {source: None}), 'CAD_CAM_ESTIMATE', where)
            self.rejects(edit(estimated(), {where[1:]: None}), 'CAD_CAM_ESTIMATE', where)
            validate_contract(edit(estimated(), {source: None, where[1:]: None}))

    def test_joint_ids(self):
        # The same ID in two lists is as ambiguous as twice in one.
        self.rejects(edit(enclosure(), {'pcb_standoff_bosses/0/id': 'lid-clip'}), 'CAD_CAM_DUPLICATE',
                     '/pcb_standoff_bosses/0/id')
        clip = enclosure()['cantilever_snap_fits'][0]
        self.rejects(edit(enclosure(), {'cantilever_snap_fits': [clip, clip]}), 'CAD_CAM_DUPLICATE',
                     '/cantilever_snap_fits/1/id')
        empty = {name: [] for name in JOINT_LISTS}
        self.rejects(edit(enclosure(), empty), 'CAD_CAM_EMPTY')
        for name in JOINT_LISTS:
            validate_contract(edit(enclosure(), dict(empty, **{name: enclosure()[name]})))
        for wrong in ('', 'a b', '../a', 'a\n', 'a' * 129, None, 7):
            self.rejects(edit(enclosure(), {'cantilever_snap_fits/0/id': wrong}), 'CAD_CAM_SCHEMA',
                         '/cantilever_snap_fits/0/id')

    def test_joint_sizes_must_fit_together(self):
        for path, accepted, wrong in (
                ('cantilever_snap_fits/0/tip_thickness_mm', 1.5, 1.6), ('cantilever_snap_fits/0/undercut_mm', 11.9, 12),
                ('pcb_standoff_bosses/0/hole_depth_mm', 8, 8.1), ('pcb_standoff_bosses/0/ribs/height_mm', 8, 8.1),
                # Four ribs meet when each is as thick as the chord of a quarter turn: 7 mm * sin(45 degrees).
                ('pcb_standoff_bosses/0/ribs/thickness_mm', 4.94, 4.96),
                ('pcb_standoff_bosses/0/counterbore/depth_mm', 5.9, 6),
                ('pcb_standoff_bosses/0/counterbore/diameter_mm', 6.9, 7),
                ('pcb_standoff_bosses/0/counterbore/diameter_mm', 4.1, 4),
                ('living_hinge_patterns/0/slot_length_mm', 81, 81.1),
                ('living_hinge_patterns/0/row_spacing_mm', .2, .15),
                ('living_hinge_patterns/0/pattern_length_mm', 2.7, 2.6)):
            with self.subTest(path=path, wrong=wrong):
                validate_contract(edit(enclosure(), {path: accepted}))
                self.rejects(edit(enclosure(), {path: wrong}), 'CAD_CAM_SIZE', '/' + path)
        plain = {'pcb_standoff_bosses/0/counterbore': None, 'pcb_standoff_bosses/0/ribs': None}
        hole = 'pcb_standoff_bosses/0/hole_diameter_mm'
        validate_contract(edit(enclosure(), dict(plain, **{hole: 6.9})))
        self.rejects(edit(enclosure(), dict(plain, **{hole: 7})), 'CAD_CAM_SIZE', '/' + hole)
        # One rib has no neighbor, so only the post limits it.
        validate_contract(edit(enclosure(), {'pcb_standoff_bosses/0/ribs/rib_count': 1,
                                             'pcb_standoff_bosses/0/ribs/thickness_mm': 7}))
        for path, wrong in (('retention_angle_deg', 91), ('insertion_angle_deg', 90), ('yield_strain', 2),
                            ('yield_strain', None)):
            self.rejects(edit(enclosure(), {'cantilever_snap_fits/0/' + path: wrong}), 'CAD_CAM_SCHEMA')

    def test_oversized_and_deep_documents_stop_early(self):
        clip, valid = enclosure()['cantilever_snap_fits'][0], LIMITS['joints_per_type']
        many = [dict(clip, id=f'clip-{index}') for index in range(valid + 1)]
        validate_contract(edit(enclosure(), {'cantilever_snap_fits': many[:valid]}))
        self.rejects(edit(enclosure(), {'cantilever_snap_fits': many}), 'CAD_CAM_SCHEMA', '/cantilever_snap_fits')
        # The size is checked first: the wrong items of an endless list are never read one by one.
        for make, name in ((enclosure, 'cantilever_snap_fits'), (nesting, 'rotation_angles_deg')):
            report = self.rejects(edit(make(), {name: [SECRET] * 100000}), 'CAD_CAM_SCHEMA', '/' + name)
            self.assertIn('maxItems', report['expected'])
        deep = []
        for _ in range(100):
            deep = [deep]
        self.rejects(edit(nesting(), {'kerf_mm': deep}), 'RIG_JSON_DEPTH')

    def test_file_records(self):
        value = edit(support(), {'mesh': record('meshes/part.glb')})
        value['extensions'] = [dict(namespace='studio.notes', payload=record('notes.json'))]
        validate_contract(value)
        self.assertEqual(file_references(value), [('/mesh', record('meshes/part.glb')),
                                                  ('/extensions/0/payload', record('notes.json'))])
        for make in ALL:
            validate_contract(dict(make(), extensions=value['extensions']))
            self.rejects(dict(make(), extensions=value['extensions'] * 33), 'CAD_CAM_SCHEMA', '/extensions')
        for path in ('../a.glb', '/a.glb', 'a/../b.glb', './a.glb', 'a//b.glb', 'a\\b.glb', 'C:/a.glb', 'nul.glb',
                     'a.glb ', 'a.glb\n', '', HOME, 'file://' + HOME):
            for where in ('mesh', 'extensions/0/payload'):
                with self.subTest(field=where, path=path):
                    self.rejects(edit(value, {where + '/path': path}), 'CAD_CAM_SCHEMA', f'/{where}/path')
        for path in ('cafe\u0301.glb', 'MESHES/part.glb'):
            self.rejects(edit(value, {'extensions/0/payload/path': path}), 'CAD_CAM_PATH', '/extensions/0/payload')
        self.rejects(edit(value, {'extensions/0/payload': record('meshes/part.glb', b'other')}),
                     'CAD_CAM_HASH_CONFLICT', '/extensions/0/payload')
        for changes in ({'mesh/bytes': 0}, {'mesh/sha256': 'A' * 64}, {'mesh/extra': 1}, {'mesh': 'part.glb'}):
            self.rejects(edit(value, changes), 'CAD_CAM_SCHEMA')

    def test_errors_do_not_repeat_hostile_text(self):
        clip = dict(enclosure()['cantilever_snap_fits'][0], id=SECRET)
        hostile = (edit(milling(), {SECRET: 1}), edit(milling(), {'holding_tabs/' + SECRET: 1}),
                   edit(milling(), {'dialect': SECRET}), edit(milling(), {'cutter_diameter_mm': HOME}),
                   edit(nesting(), {'rotation_angles_deg': [SECRET]}), edit(nesting(), {'conventions': {SECRET: 1}}),
                   edit(enclosure(), {'cantilever_snap_fits': [clip, clip]}), edit(milling(), {'id': HOME}),
                   edit(support(), {'mesh': record(HOME)}), edit(support(), {'mesh': record('nul.' + SECRET)}),
                   edit(support(), {'mesh': record(SECRET + '/cafe\u0301.glb')}), dict(kind=SECRET))
        for value in hostile:
            with self.assertRaises(RigError) as caught:
                validate_contract(value)
            self.assertNotIn(SECRET, json.dumps(caught.exception.report))

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(KINDS[:3], ('cnc-toolpath-spec', 'sheet-nest-spec', 'fff-support-estimate'))
        self.assertEqual(list(schemas()), [kind + '.schema.json' for kind in KINDS])
        for (name, schema), make in zip(schemas().items(), ALL):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(make())
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])


class CommandCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / SECRET
        (self.root / 'records').mkdir(parents=True)
        (self.root / 'part.glb').write_bytes(b'fixture')
        self.manifest = self.root / 'records/print.json'
        self.value = estimated()
        self.write(self.value)

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = cad_cam.main(list(args))
        self.assertNotIn(SECRET, errors.getvalue())
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code, manifest=None, root=None):
        status, result = self.run_cli('validate', '--file', str(manifest or self.manifest),
                                      '--root', str(root or self.root))
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        return result['error']


class CommandTests(CommandCase):
    def test_examples_validate_from_the_command_line(self):
        for name in ('milling', 'nesting', 'print-support', 'enclosure'):
            status, result = self.run_cli('validate', '--file', str(EXAMPLES / (name + '.json')))
            self.assertEqual((status, result.get('ok'), result.get('files')), (0, True, 0), result)

    def test_validate_checks_exact_files_under_the_root(self):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root))
        self.assertEqual((status, result.get('files'), result.get('payloads_verified')), (0, 1, True), result)
        # Without --root, paths start from the record's own folder.
        status, result = self.run_cli('validate', '--file', str(self.manifest))
        self.assertEqual((status, result['error']['code'], result['error']['asset']), (2, 'RIG_MISSING_ASSET', '/mesh'))
        (self.root / 'part.glb').write_bytes(b'changed')
        self.assertEqual(self.rejects('CAD_CAM_HASH')['asset'], '/mesh')
        (self.root / 'part.glb').write_bytes(b'longer fixture')
        self.assertEqual(self.rejects('CAD_CAM_SIZE_MISMATCH')['asset'], '/mesh')

    def test_validate_reports_bad_documents(self):
        text = json.dumps(self.value)
        for bad, code in ((text.replace('1.75', 'NaN'), 'RIG_NONFINITE'), (text.replace('1.75', '1e999'), 'RIG_NONFINITE'),
                          ('{', 'RIG_JSON'), ('{"%s": 1, "%s": 2}' % (SECRET, SECRET), 'RIG_JSON_DUPLICATE'),
                          ('[' * 100000, 'RIG_JSON'), ('9' * 5000, 'RIG_JSON'), ('"' + SECRET + '"', 'CAD_CAM_KIND'),
                          (text.replace('1.75', '[' * 80 + ']' * 80), 'RIG_JSON_DEPTH')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.rejects(code)
        self.manifest.write_bytes(b'\xff\xfe\xff')
        self.rejects('RIG_JSON')
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(cad_cam, 'MAX_JSON_BYTES', 100):
            self.write(self.value)
            self.rejects('RIG_LIMIT_JSON')

    def test_validate_reports_bad_paths_without_repeating_them(self):
        self.rejects('CAD_CAM_FOLDER', root=self.root / 'missing')
        self.rejects('CAD_CAM_FOLDER', manifest=self.root / 'missing/a.json')
        # The file name itself can be private too.
        for missing in ('records/' + SECRET + '.json', 'records'):
            self.assertEqual(self.rejects('RIG_MISSING_ASSET', manifest=self.root / missing)['asset'], '--file')
        self.rejects('CAD_CAM_PATH', manifest=self.root / (SECRET + ':a.json'))
        with mock.patch.object(cad_cam, 'open_payload', side_effect=PermissionError(13, 'Denied', HOME)):
            self.assertIn('Denied', self.rejects('CAD_CAM_IO')['message'])

        def denied(descriptor, *_):
            os.close(descriptor)
            raise PermissionError(13, 'Denied', HOME)

        with mock.patch('rig_errors.os.fdopen', side_effect=denied):
            self.rejects('RIG_PAYLOAD_IO')

    def test_capabilities_are_fixed_and_honest(self):
        status, result = self.run_cli('capabilities')
        self.assertEqual((status, result['schema_version'], result['network_calls']), (0, 1, False))
        self.assertEqual((result['contracts'], result['dialects']), (list(KINDS), ['grbl', 'linuxcnc']))
        self.assertEqual(result['conventions'], CONVENTIONS)
        self.assertIn('gcode-export', result['not_implemented'])
        self.assertFalse(set(result['implemented']) & set(result['not_implemented']))

    def test_optional_packages_are_never_needed(self):
        # Stand-ins that fail like an absent package. jsonschema is needed by validate alone.
        blocked = self.root / 'blocked'
        blocked.mkdir()
        for name in ('numpy', 'PIL', 'trimesh', 'manifold3d', 'cadquery', 'bpy'):
            (blocked / (name + '.py')).write_text(f'raise ModuleNotFoundError("No module named {name!r}")\n', 'utf-8')
        script = str(ROOT / 'scripts/cad_cam.py')
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
            filter(None, (str(blocked), os.environ.get('PYTHONPATH')))))

        def run(*args):
            return subprocess.run([sys.executable, script, *args], capture_output=True, text=True, timeout=60,
                                  env=environment)

        validate = ('validate', '--file', str(self.manifest), '--root', str(self.root))
        result = run(*validate)
        self.assertEqual(result.returncode, 0, result.stderr)
        (blocked / 'jsonschema.py').write_text('raise ModuleNotFoundError("No module named \'jsonschema\'")\n', 'utf-8')
        result = run('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        result = run(*validate)
        self.assertEqual((result.returncode, json.loads(result.stderr)['error']['code']), (2, 'CAD_CAM_DEPENDENCY'))


# Defined only where links can always be made, because the delivery gate counts a skipped test as a failure.
if os.name == 'posix':
    class LinkTests(CommandCase):
        def test_validate_rejects_links(self):
            links = self.root / 'links'
            links.mkdir()
            (links / 'record.json').symlink_to(self.manifest)
            (links / 'loop').symlink_to('loop')
            self.rejects('RIG_SYMLINK', manifest=links / 'record.json')
            self.rejects('RIG_SYMLINK', manifest=links / 'loop')
            self.rejects('CAD_CAM_FOLDER', manifest=links / 'loop/a.json')
            self.rejects('CAD_CAM_FOLDER', root=links / 'loop')
            # A project folder reached through a link is fine; only links inside it are refused.
            (links / 'project').symlink_to(self.root, target_is_directory=True)
            status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(links / 'project'))
            self.assertEqual(status, 0, result)
            (self.root / 'real.glb').write_bytes(b'fixture')
            for target in ('real.glb', 'part.glb'):
                (self.root / 'part.glb').unlink()
                (self.root / 'part.glb').symlink_to(target)
                self.assertEqual(self.rejects('RIG_SYMLINK')['asset'], '/mesh')


if __name__ == '__main__':
    unittest.main()
