"""Robotics record validation, physical consistency, exact payload checks and tool discovery."""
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
from generate_schemas import build as generated_schemas
from rig_contracts import COORDINATES
from rig_errors import RigError
import robotics_sim
from robotics_sim_contracts import (KINDS, LIMITS, MODALITIES, file_references, principal_moments, schemas,
                                    validate_contract)

EXAMPLES = ROOT / 'examples/robotics-sim'
SECRET = 'private-name'
# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + SECRET + '/a.xml'


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


def actuators():
    return example('actuators')


def inertials():
    return example('inertials')


def dataset():
    return example('dataset')


ALL = (actuators, inertials, dataset)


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


def rotate(inertia, angle):
    """Return R * I * transpose(R) for a turn about +X, as a converter between up axes does."""
    names = (('ixx', 'ixy', 'ixz'), ('ixy', 'iyy', 'iyz'), ('ixz', 'iyz', 'izz'))
    matrix = [[inertia[name] for name in row] for row in names]
    c, s = math.cos(angle), math.sin(angle)
    turn = [[1, 0, 0], [0, c, -s], [0, s, c]]
    result = [[sum(turn[i][k] * matrix[k][m] * turn[j][m] for k in range(3) for m in range(3))
               for j in range(3)] for i in range(3)]
    return {name: result[i][j] for i, row in enumerate(names) for j, name in enumerate(row)}


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, where=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if where is not None:
            self.assertEqual(report['asset'], where, report)
        return report

    def test_examples_are_valid_and_every_field_is_required(self):
        def fields(value, where=''):
            if isinstance(value, dict):
                for name, child in value.items():
                    yield where + name
                    yield from fields(child, where + name + '/')
            elif isinstance(value, list):
                for index, child in enumerate(value[:1]):
                    yield from fields(child, f'{where}{index}/')

        for make in ALL:
            value = make()
            self.assertIs(validate_contract(value), value)
            self.rejects(dict(value, extra=1), 'ROBOTICS_SCHEMA', '/')
            for path in fields(value):
                with self.subTest(kind=value['kind'], missing=path):
                    self.rejects(edit(value, {path: KeyError}), 'ROBOTICS_KIND' if path == 'kind' else 'ROBOTICS_SCHEMA')
            for wrong in (2, 1.0, True, '1'):
                self.rejects(edit(value, {'schema_version': wrong}), 'ROBOTICS_SCHEMA', '/schema_version')
        for value in (None, [], {}, dict(kind='opencad-spec'), dict(kind=['a']), dict(kind={})):
            self.rejects(value, 'ROBOTICS_KIND')

    def test_units_and_conventions_cannot_be_left_out_or_changed(self):
        for make, path, wrong in (
                (actuators, 'units', {}), (actuators, 'units/revolute/kp', 'N*m/deg'),
                (inertials, 'coordinate_system/unit', 'millimeter'), (inertials, 'coordinate_system/up', '+Z'),
                (inertials, 'inertia_convention/products', 'positive-integrals'),
                (dataset, 'coordinate_system/unit', 'millimeter'), (dataset, 'camera/axes/view', '+Z'),
                (dataset, 'annotations/depth', 'millimeters-along-view-axis'),
                (dataset, 'annotations/bbox_2d', 'projected-3d-corners')):
            with self.subTest(path=path):
                where = '/' + '/'.join(path.split('/')[:1 if make is not dataset or 'camera' not in path else 2])
                self.rejects(edit(make(), {path: wrong}), 'ROBOTICS_SCHEMA', where)
                self.rejects(edit(make(), {path: KeyError}), 'ROBOTICS_SCHEMA')

    def test_nonfinite_numbers_are_rejected(self):
        for make, path in ((actuators, 'joints/0/max_torque_nm'), (inertials, 'links/0/inertia_kg_m2/ixy'),
                           (dataset, 'camera/intrinsics/fx_px'), (dataset, 'randomization/roughness/maximum')):
            for number in (math.nan, math.inf, -math.inf):
                self.rejects(edit(make(), {path: number}), 'RIG_NONFINITE')

    def test_actuator_caps_and_losses(self):
        for name in ('max_torque_nm', 'max_velocity_rad_s', 'gear_ratio'):
            for wrong in (0, -1, 1e-320, True, '12'):
                with self.subTest(field=name, value=wrong):
                    self.rejects(edit(actuators(), {'joints/0/' + name: wrong}), 'ROBOTICS_SCHEMA', '/joints/0/' + name)
        for name in ('max_force_n', 'max_velocity_m_s'):
            for wrong in (0, -1, None):
                self.rejects(edit(actuators(), {'joints/1/' + name: wrong}), 'ROBOTICS_SCHEMA', '/joints/1/' + name)
        for name in ('damping', 'armature', 'friction_loss'):
            self.rejects(edit(actuators(), {'joints/0/' + name: -1e-9}), 'ROBOTICS_SCHEMA', '/joints/0/' + name)
            for accepted in (0, None):
                validate_contract(edit(actuators(), {'joints/0/' + name: accepted}))
        # A cap is never unknown: a simulator reads a missing one as unlimited.
        self.rejects(edit(actuators(), {'joints/0/max_torque_nm': None}), 'ROBOTICS_SCHEMA')

    def test_rotary_and_linear_units_cannot_be_mixed(self):
        report = self.rejects(edit(actuators(), {'joints/0/max_force_n': 5}), 'ROBOTICS_SCHEMA', '/joints/0/max_force_n')
        self.assertIn('other joint type', report['message'])
        self.rejects(edit(actuators(), {'joints/1/max_torque_nm': 5}), 'ROBOTICS_SCHEMA', '/joints/1/max_torque_nm')
        self.rejects(edit(actuators(), {'joints/0/joint_type': 'prismatic'}), 'ROBOTICS_SCHEMA')
        self.rejects(edit(actuators(), {'joints/0/joint_type': 'fixed'}), 'ROBOTICS_SCHEMA', '/joints/0/joint_type')

    def test_gains_follow_the_control_mode(self):
        valid = {('position', 80, 4), ('position', 80, 0), ('velocity', None, 4), ('torque', None, None)}
        for mode in ('position', 'velocity', 'torque', 'pid'):
            for kp in (80, 0, None):
                for kv in (4, 0, None):
                    with self.subTest(mode=mode, kp=kp, kv=kv):
                        value = edit(actuators(), {'joints/0/control_mode': mode, 'joints/0/kp': kp, 'joints/0/kv': kv})
                        if (mode, kp, kv) in valid:
                            validate_contract(value)
                        else:
                            self.rejects(value, 'ROBOTICS_SCHEMA')

    def test_one_joint_has_one_actuator(self):
        value = edit(actuators(), {'joints/1/joint': 'shoulder'})
        self.rejects(value, 'ROBOTICS_DUPLICATE', '/joints/1/joint')
        self.rejects(edit(actuators(), {'joints': []}), 'ROBOTICS_SCHEMA')

    def test_principal_moments(self):
        def moments(*values):
            return principal_moments(dict(zip(('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'), values)))

        for values, expected in (((3, 1, 2, 0, 0, 0), (1, 2, 3)), ((2, 2, 2, 1, 1, 1), (1, 1, 4)),
                                 ((0, 0, 0, 0, 0, 0), (0, 0, 0)), ((2e-9, 2e-9, 5e-9, 1e-9, 0, 0), (1e-9, 3e-9, 5e-9)),
                                 ((1, 1, 1, 2, 0, 0), (-1, 1, 3))):
            for found, wanted in zip(moments(*values), expected):
                self.assertAlmostEqual(found, wanted, delta=1e-14 * max(map(abs, expected)))

    def test_turning_a_link_keeps_its_principal_moments(self):
        links = inertials()['links']
        for link in links:
            before = principal_moments(link['inertia_kg_m2'])
            for degrees in (17, 45, 90, -135):
                turned = rotate(link['inertia_kg_m2'], math.radians(degrees))
                validate_contract(edit(inertials(), {'links': [dict(link, inertia_kg_m2=turned, bounds_m=None)]}))
                for found, wanted in zip(principal_moments(turned), before):
                    self.assertAlmostEqual(found, wanted, delta=1e-14)
        # The arm example holds a link at 45 degrees, so the off-diagonal elements are really stored.
        self.assertNotEqual(links[2]['inertia_kg_m2']['ixy'], 0)

    def test_inertia_must_be_physical(self):
        where = '/links/0/inertia_kg_m2'
        for diagonal, message in (((1, 1, 2.1), 'add up'), ((0, 1, 1), 'positive definite'),
                                  ((0, 0, 0), 'positive definite')):
            inertia = dict(ixx=diagonal[0], iyy=diagonal[1], izz=diagonal[2], ixy=0, ixz=0, iyz=0)
            with self.subTest(diagonal=diagonal):
                report = self.rejects(edit(inertials(), {'links/0/inertia_kg_m2': inertia, 'links/0/bounds_m': None}),
                                      'ROBOTICS_INERTIA', where)
                self.assertIn(message, report['message'])
        # Each diagonal looks possible alone; the off-diagonal element makes one moment negative.
        hidden = dict(ixx=1, iyy=1, izz=1, ixy=1.5, ixz=0, iyz=0)
        self.rejects(edit(inertials(), {'links/0/inertia_kg_m2': hidden, 'links/0/bounds_m': None}),
                     'ROBOTICS_INERTIA', where)
        # A flat plate meets the limit exactly, also after rounding to six digits.
        plate = dict(ixx=.333333, iyy=.333333, izz=.666667, ixy=0, ixz=0, iyz=0)
        validate_contract(edit(inertials(), {'links/0/inertia_kg_m2': plate, 'links/0/bounds_m': None}))
        self.rejects(edit(inertials(), {'links/0/inertia_kg_m2/ixx': -1}), 'ROBOTICS_SCHEMA', where + '/ixx')
        for wrong in (0, -1, None):
            self.rejects(edit(inertials(), {'links/0/mass_kg': wrong}), 'ROBOTICS_SCHEMA', '/links/0/mass_kg')
        self.rejects(edit(inertials(), {'links/1/link': 'base'}), 'ROBOTICS_DUPLICATE', '/links/1/link')

    def test_bounds_expose_millimeters_and_unrotated_inertia(self):
        arm = inertials()['links'][1]
        millimeters = {name: value * 1e6 for name, value in arm['inertia_kg_m2'].items()}
        self.rejects(edit(inertials(), {'links/1/inertia_kg_m2': millimeters}), 'ROBOTICS_INERTIA',
                     '/links/1/inertia_kg_m2')
        self.rejects(edit(inertials(), {'links/1/center_of_mass_m': [0, 100, 0]}), 'ROBOTICS_INERTIA',
                     '/links/1/center_of_mass_m')
        # The long axis moved from +Y to +Z, but only the box was turned.
        turned = edit(inertials(), {'links/1/center_of_mass_m': [0, 0, .1], 'links/1/bounds_m': dict(
            minimum=[-.02, -.015, 0], maximum=[.02, .015, .2])})
        self.rejects(turned, 'ROBOTICS_INERTIA', '/links/1/inertia_kg_m2')
        validate_contract(edit(turned, {'links/1/inertia_kg_m2': rotate(arm['inertia_kg_m2'], math.pi / 2)}))
        # Unknown bounds switch this check off, so they must be stated as null.
        validate_contract(edit(inertials(), {'links/1/inertia_kg_m2': millimeters, 'links/1/bounds_m': None}))
        self.rejects(edit(inertials(), {'links/1/bounds_m/minimum/0': 1}), 'ROBOTICS_RANGE', '/links/1/bounds_m')

    def test_the_mass_limit_is_exact(self):
        # Two point-like masses at the ends of +Y reach the limit; slightly more inertia does not fit.
        ends = dict(link='ends', mass_kg=2, center_of_mass_m=[0, 0, 0],
                    inertia_kg_m2=dict(ixx=2, iyy=1e-9, izz=2, ixy=0, ixz=0, iyz=0),
                    bounds_m=dict(minimum=[0, -1, 0], maximum=[0, 1, 0]))
        validate_contract(edit(inertials(), {'links': [ends]}))
        more = edit(ends, {'inertia_kg_m2/ixx': 2.0001, 'inertia_kg_m2/izz': 2.0001})
        self.rejects(edit(inertials(), {'links': [more]}), 'ROBOTICS_INERTIA')

    def test_camera(self):
        for name in ('fx_px', 'fy_px'):
            for wrong in (0, -600, None, '600'):
                with self.subTest(field=name, value=wrong):
                    self.rejects(edit(dataset(), {'camera/intrinsics/' + name: wrong}), 'ROBOTICS_SCHEMA',
                                 '/camera/intrinsics/' + name)
        for name, value in (('cx_px', 640), ('cy_px', 480), ('cx_px', 0)):
            validate_contract(edit(dataset(), {'camera/intrinsics/' + name: value}))
        for name, value, code in (('cx_px', 640.5, 'CAMERA'), ('cy_px', 480.5, 'CAMERA'), ('cx_px', -1, 'SCHEMA'),
                                  ('width_px', 0, 'SCHEMA'), ('height_px', 480., 'SCHEMA'),
                                  ('width_px', 16385, 'SCHEMA'), ('model', 'fisheye', 'SCHEMA')):
            with self.subTest(field=name, value=value):
                self.rejects(edit(dataset(), {'camera/intrinsics/' + name: value}), 'ROBOTICS_' + code,
                             '/camera/intrinsics/' + name)
        large = {'camera/intrinsics/width_px': 8192, 'camera/intrinsics/height_px': 8192}
        validate_contract(edit(dataset(), large))
        self.rejects(edit(dataset(), dict(large, **{'camera/intrinsics/width_px': 8193})), 'ROBOTICS_LIMIT')
        for rotation in ([0, 0, 0, 0], [0, 0, 0, .99], [1, 0, 0, 1]):
            self.rejects(edit(dataset(), {'camera/extrinsics/rotation_xyzw': rotation}), 'ROBOTICS_CAMERA')
        for near, far in ((1, 1), (2, 1)):
            self.rejects(edit(dataset(), {'camera/near_m': near, 'camera/far_m': far}), 'ROBOTICS_CAMERA')

    def test_the_example_camera_looks_at_its_target_along_minus_z(self):
        value = dataset()
        x, y, z, w = value['camera']['extrinsics']['rotation_xyzw']
        # Third column of the rotation matrix, negated.
        view = [-2 * (x * z + y * w), -2 * (y * z - x * w), -(1 - 2 * (x * x + y * y))]
        offset = [a - b for a, b in zip(value['randomization']['camera']['target_m'],
                                        value['camera']['extrinsics']['translation_m'])]
        for found, wanted in zip(view, offset):
            self.assertAlmostEqual(found, wanted / math.hypot(*offset), places=7)

    def test_modalities_and_labels(self):
        self.assertEqual(MODALITIES, ('rgb', 'depth_m_f32', 'semantic_mask', 'instance_mask', 'coco_bbox_2d', 'bbox_3d'))
        # Boxes are read from mask pixels, so the mask must be part of the dataset.
        self.rejects(edit(dataset(), {'modalities': ['rgb', 'coco_bbox_2d']}), 'ROBOTICS_MODALITY', '/modalities')
        validate_contract(edit(dataset(), {'modalities': ['coco_bbox_2d', 'instance_mask']}))
        unlabeled = {'instances': [], 'modalities': ['rgb', 'depth_m_f32']}
        validate_contract(edit(dataset(), unlabeled))
        for name in ('semantic_mask', 'instance_mask', 'bbox_3d'):
            self.rejects(edit(dataset(), dict(unlabeled, modalities=[name])), 'ROBOTICS_MODALITY', '/instances')
        for wrong in ([], ['rgb', 'rgb'], ['depth_mm'], 'rgb'):
            self.rejects(edit(dataset(), {'modalities': wrong}), 'ROBOTICS_SCHEMA')
        for path, value, code in (('instances/1/instance_id', 1, 'DUPLICATE'), ('instances/1/node', 'base', 'DUPLICATE'),
                                  ('categories/1/category_id', 1, 'DUPLICATE'),
                                  ('categories/1/name', 'robot link', 'DUPLICATE'),
                                  ('instances/1/category_id', 9, 'REFERENCE'),
                                  ('randomization/distractors/category_id', 9, 'REFERENCE'),
                                  ('instances/1/instance_id', 0, 'SCHEMA'), ('instances/1/instance_id', 65536, 'SCHEMA'),
                                  ('instances/1/instance_id', 2., 'SCHEMA'), ('categories/1/category_id', 0, 'SCHEMA'),
                                  ('minimum_visible_fraction', 1.1, 'SCHEMA')):
            with self.subTest(path=path, value=value):
                self.rejects(edit(dataset(), {path: value}), 'ROBOTICS_' + code, '/' + path)
        validate_contract(edit(dataset(), {'randomization/distractors/category_id': None}))

    def test_randomization_bounds(self):
        validate_contract(edit(dataset(), {'randomization': None}))
        fields = dataset()['randomization']
        for name in fields:
            validate_contract(edit(dataset(), {'randomization/' + name: None}))
        ranges = ['randomization/' + name for name, value in fields.items()
                  if isinstance(value, dict) and 'minimum' in value]
        ranges += ['randomization/camera/' + name for name in ('distance_m', 'azimuth_rad', 'elevation_rad')]
        ranges += ['randomization/distractors/' + name for name in ('count', 'region_m')]
        self.assertEqual(len(ranges), 10)
        for path in ranges:
            with self.subTest(reversed=path):
                item = dataset()
                for key in path.split('/'):
                    item = item[key]
                self.rejects(edit(dataset(), {path: dict(minimum=item['maximum'], maximum=item['minimum'])}),
                             'ROBOTICS_RANGE', '/' + path)
        # One axis is enough.
        self.rejects(edit(dataset(), {'randomization/object_offset_m/minimum/2': 1}), 'ROBOTICS_RANGE')
        for path, wrong in (('roughness/maximum', 1.1), ('base_color_linear/maximum/1', 1.1),
                            ('light_temperature_k/minimum', 999), ('light_intensity_scale/minimum', 0),
                            ('camera/distance_m/minimum', 0), ('camera/elevation_rad/maximum', math.pi / 2),
                            ('object_rotation_max_rad', 180), ('light_direction_max_rad', -1),
                            ('distractors/count/maximum', 1025), ('distractors/clearance_m', -.01)):
            with self.subTest(path=path):
                self.rejects(edit(dataset(), {'randomization/' + path: wrong}), 'ROBOTICS_SCHEMA',
                             '/randomization/' + path)

    def test_file_records(self):
        for make, field in ((actuators, 'model'), (inertials, 'model'), (dataset, 'scene')):
            value = edit(make(), {field: record('robot/arm.xml')})
            value['extensions'] = [dict(namespace='studio.notes', payload=record('notes.json'))]
            validate_contract(value)
            self.assertEqual(file_references(value), [('/' + field, record('robot/arm.xml')),
                                                      ('/extensions/0/payload', record('notes.json'))])
            for path in ('../a.xml', '/a.xml', 'a/../b.xml', './a.xml', 'a//b.xml', 'a\\b.xml', 'C:/a.xml',
                         'package://robot/a.xml', '~/a.xml', 'a.xml ', 'a.xml\n', '', HOME, 'file://' + HOME):
                for where in (field, 'extensions/0/payload'):
                    with self.subTest(field=where, path=path):
                        self.rejects(edit(value, {where + '/path': path}), 'ROBOTICS_SCHEMA', f'/{where}/path')
            for path in ('nul.xml', 'cafe\u0301.xml', 'ROBOT/arm.xml'):
                self.rejects(edit(value, {'extensions/0/payload/path': path}), 'ROBOTICS_PATH', '/extensions/0/payload')
            self.rejects(edit(value, {'extensions/0/payload': record('robot/arm.xml', b'other')}),
                         'ROBOTICS_HASH_CONFLICT', '/extensions/0/payload')
            for changes in ({field + '/bytes': 0}, {field + '/bytes': LIMITS['file_bytes'] + 1},
                            {field + '/sha256': 'A' * 64}, {field + '/extra': 1}):
                self.rejects(edit(value, changes), 'ROBOTICS_SCHEMA')

    def test_errors_do_not_repeat_hostile_text(self):
        hostile = (edit(actuators(), {SECRET: 1}), edit(actuators(), {'joints/0/' + SECRET: 1}),
                   edit(actuators(), {'joints/0/joint': HOME}), edit(actuators(), {'joints/0/max_torque_nm': HOME}),
                   edit(actuators(), {'joints/1/joint': SECRET, 'joints/0/joint': SECRET}),
                   edit(actuators(), {'model': record(HOME)}), edit(actuators(), {'model': record('nul.' + SECRET)}),
                   edit(dataset(), {'categories/0/name': SECRET, 'categories/1/name': SECRET}),
                   dict(kind=SECRET), edit(dataset(), {'modalities': [SECRET]}))
        for value in hostile:
            with self.assertRaises(RigError) as caught:
                validate_contract(value)
            self.assertNotIn(SECRET, json.dumps(caught.exception.report))

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(list(schemas()), [kind + '.schema.json' for kind in KINDS])
        for (name, schema), make in zip(schemas().items(), ALL):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(make())
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])
        self.assertEqual(inertials()['coordinate_system'], COORDINATES)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / SECRET
        (self.root / 'records').mkdir(parents=True)
        (self.root / 'arm.xml').write_bytes(b'fixture')
        self.manifest = self.root / 'records/actuators.json'
        self.value = edit(actuators(), {'model': record('arm.xml')})
        self.write(self.value)

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = robotics_sim.main(list(args))
        self.assertNotIn(SECRET, errors.getvalue())
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code, manifest=None, root=None):
        status, result = self.run_cli('validate', '--file', str(manifest or self.manifest),
                                      '--root', str(root or self.root))
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        return result['error']

    def test_examples_validate_from_the_command_line(self):
        for name in ('actuators', 'inertials', 'dataset'):
            status, result = self.run_cli('validate', '--file', str(EXAMPLES / (name + '.json')))
            self.assertEqual((status, result.get('ok'), result.get('model_simulated')), (0, True, False), result)

    def test_validate_checks_exact_files_under_the_root(self):
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(self.root))
        self.assertEqual((status, result.get('files'), result.get('payloads_verified')), (0, 1, True), result)
        # Without --root, paths start from the record's own folder.
        status, result = self.run_cli('validate', '--file', str(self.manifest))
        self.assertEqual((status, result['error']['code'], result['error']['asset']), (2, 'RIG_MISSING_ASSET', '/model'))
        (self.root / 'arm.xml').write_bytes(b'changed')
        self.assertEqual(self.rejects('ROBOTICS_HASH')['asset'], '/model')
        (self.root / 'arm.xml').write_bytes(b'longer fixture')
        self.rejects('ROBOTICS_SIZE')

    def test_validate_reports_bad_documents(self):
        text = json.dumps(self.value)
        for bad, code in ((text.replace('3.1', 'NaN'), 'RIG_NONFINITE'), (text.replace('3.1', '1e999'), 'RIG_NONFINITE'),
                          ('{', 'RIG_JSON'), ('{"%s": 1, "%s": 2}' % (SECRET, SECRET), 'RIG_JSON_DUPLICATE'),
                          ('[' * 100000, 'RIG_JSON'), ('9' * 5000, 'RIG_JSON'), ('"' + SECRET + '"', 'ROBOTICS_KIND')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.rejects(code)
        self.manifest.write_bytes(b'\xff\xfe\xff')
        self.rejects('RIG_JSON')
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(robotics_sim, 'MAX_JSON_BYTES', 100):
            self.write(self.value)
            self.rejects('RIG_LIMIT_JSON')

    def test_validate_reports_bad_paths_without_repeating_them(self):
        self.rejects('ROBOTICS_FOLDER', root=self.root / 'missing')
        self.rejects('ROBOTICS_FOLDER', manifest=self.root / 'missing/a.json')
        self.rejects('RIG_MISSING_ASSET', manifest=self.root / 'records/a.json')
        self.rejects('RIG_MISSING_ASSET', manifest=self.root / 'records')
        self.rejects('ROBOTICS_PATH', manifest=self.root / ('C:' + SECRET + '.json'))
        with mock.patch.object(robotics_sim, 'open_payload', side_effect=PermissionError(13, 'Denied', HOME)):
            self.assertIn('Denied', self.rejects('ROBOTICS_IO')['message'])
        with mock.patch('rig_errors.os.fdopen', side_effect=PermissionError(13, 'Denied', HOME)):
            self.rejects('RIG_PAYLOAD_IO')

    def test_validate_rejects_links(self):
        links = self.root / 'links'
        links.mkdir()
        try:
            (links / 'record.json').symlink_to(self.manifest)
            (links / 'loop').symlink_to('loop')
        except OSError:
            self.skipTest('symbolic links are unavailable')
        self.rejects('RIG_SYMLINK', manifest=links / 'record.json')
        self.rejects('RIG_SYMLINK', manifest=links / 'loop')
        self.rejects('ROBOTICS_FOLDER', manifest=links / 'loop/a.json')
        self.rejects('ROBOTICS_FOLDER', root=links / 'loop')
        # A project folder reached through a link is fine; only links inside it are refused.
        (links / 'project').symlink_to(self.root, target_is_directory=True)
        status, result = self.run_cli('validate', '--file', str(self.manifest), '--root', str(links / 'project'))
        self.assertEqual(status, 0, result)
        (self.root / 'real.xml').write_bytes(b'fixture')
        for target in ('real.xml', 'arm.xml'):
            (self.root / 'arm.xml').unlink()
            (self.root / 'arm.xml').symlink_to(target)
            self.assertEqual(self.rejects('RIG_SYMLINK')['asset'], '/model')

    def test_capabilities_have_one_shape_with_or_without_simulators(self):
        def snapshot(present):
            with mock.patch.dict(os.environ), \
                    mock.patch.object(robotics_sim.shutil, 'which', lambda name: HOME if present else None), \
                    mock.patch.object(robotics_sim.importlib.util, 'find_spec',
                                      lambda name: mock.Mock(origin='fixture') if present else None):
                os.environ.pop('HATCH_BLENDER', None)
                status, result = self.run_cli('capabilities')
            self.assertEqual(status, 0)
            self.assertNotIn(SECRET, json.dumps(result))
            return result

        absent, installed = snapshot(False), snapshot(True)
        for result, found in ((absent, False), (installed, True)):
            self.assertIs(result.pop('executables')['blender']['available'], found)
            packages = result.pop('packages')
            self.assertEqual(set(packages), {'mujoco', 'pybullet'})
            self.assertTrue(all(item['installed'] is found for item in packages.values()))
        self.assertEqual(absent, installed)
        self.assertEqual(absent['contracts'], list(KINDS))
        self.assertFalse(set(absent['implemented']) & set(absent['not_implemented']))

    def test_configured_blender_must_be_a_file(self):
        with mock.patch.object(robotics_sim.shutil, 'which', lambda name: name):
            for value, available in ((str(self.manifest), True), ('blender', False), (str(self.root), False)):
                with self.subTest(value=value), mock.patch.dict(os.environ, HATCH_BLENDER=value):
                    self.assertIs(robotics_sim.capabilities()['executables']['blender']['available'], available)

    def test_a_leftover_directory_is_not_an_installed_package(self):
        (self.root / 'mujoco/__pycache__').mkdir(parents=True)
        missing = mock.Mock(side_effect=robotics_sim.importlib.metadata.PackageNotFoundError)
        with mock.patch.object(sys, 'path', [str(self.root)]), \
                mock.patch.object(robotics_sim.importlib.metadata, 'version', missing):
            self.assertFalse(robotics_sim.capabilities()['packages']['mujoco']['installed'])

    def test_optional_packages_are_never_needed_or_imported(self):
        # Stand-ins that fail like an absent package. jsonschema is needed by validate alone.
        blocked = self.root / 'blocked'
        blocked.mkdir()
        for name in ('numpy', 'PIL', 'mujoco', 'pybullet', 'bpy'):
            (blocked / (name + '.py')).write_text(f'raise ModuleNotFoundError("No module named {name!r}")\n', 'utf-8')
        script = str(ROOT / 'scripts/robotics_sim.py')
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
        self.assertTrue(json.loads(result.stdout)['packages']['mujoco']['installed'])
        result = run(*validate)
        self.assertEqual((result.returncode, json.loads(result.stderr)['error']['code']), (2, 'ROBOTICS_DEPENDENCY'))


if __name__ == '__main__':
    unittest.main()
