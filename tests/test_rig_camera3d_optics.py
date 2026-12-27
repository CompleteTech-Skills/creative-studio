"""Physical camera adapter tests; optional actual Blender gate is explicit."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_blender import BLENDER_LIMITS, _preflight, camera_world, optical_plan
from camera3d_math import field_of_view, projection_matrix, project, world_transform, scene_camera_optics, with_field_of_view
import verify_camera3d_optics


class CameraOptics(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.camera = json.loads((ROOT / 'examples/camera3d/main-camera.json').read_text())

    def test_render_limit_fixture_detects_missing_or_wrong_aspect_errors(self):
        def run_fixture(fault=None):
            applied = []
            discarded = []

            def apply(scene, optics, render, *, world_matrix):
                width, height = render['width'], render['height']
                aspect = render['pixel_aspect']
                x = max(1, aspect['numerator'] / aspect['denominator'])
                y = max(1, aspect['denominator'] / aspect['numerator'])
                for key, value, low, high in (('resolution_x', width, 4, 65536),
                                              ('resolution_y', height, 4, 65536),
                                              ('pixel_aspect_x', x, 1, 200),
                                              ('pixel_aspect_y', y, 1, 200)):
                    if not low <= value <= high:
                        if fault == ('missing', key):
                            continue
                        if fault == ('wrong', key):
                            key = 'resolution_x'
                        raise ValueError(f'camera3d Blender supports {key} from {low} to {high}')
                applied.append((x, y))
                return object()

            verify_camera3d_optics.check_render_limits(
                apply, None, self.optics, self.render, None, discarded.append)
            self.assertIn((200, 1), applied)
            self.assertIn((1, 200), applied)
            self.assertEqual(len(applied), len(discarded))

        run_fixture()
        for key in ('pixel_aspect_x', 'pixel_aspect_y'):
            for fault in ('missing', 'wrong'):
                with self.subTest(key=key, fault=fault), self.assertRaises((AssertionError, ValueError)):
                    run_fixture((fault, key))

    def test_fov_gate_and_shift_mapping(self):
        self.assertAlmostEqual(math.degrees(field_of_view(self.optics, self.render)[0]), 39.597752709, places=8)
        self.optics['projection'].update(shift_x=.1, shift_y=.2)
        self.render['overscan'] = 2
        self.render['max_pixels'] = 360 * 240 * 4
        plan = optical_plan(self.optics, self.render)
        self.assertEqual(plan['sensor_width'], 72)
        self.assertAlmostEqual(plan['shift_x'], -.05)
        self.assertAlmostEqual(plan['shift_y'], -.2 / 3)
        self.assertAlmostEqual(projection_matrix(self.optics, self.render)[0, 2], -.1)

    def test_orthographic_depth_independence(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=3,
                                        shift_x=.2, shift_y=-.1, near_clip_m=.1, far_clip_m=100)
        plan = optical_plan(self.optics, self.render)
        self.assertAlmostEqual(plan['ortho_scale'], 4.5)
        self.assertEqual(plan['sensor_width'], 36.0)
        for height in (.1, 10000):
            self.optics['projection']['orthographic_height_m'] = height
            resized = optical_plan(self.optics, self.render)
            self.assertEqual(resized['sensor_width'], 36.0)
            self.assertAlmostEqual(resized['ortho_scale'], height * 1.5)
        self.optics['projection']['orthographic_height_m'] = 3
        matrix = projection_matrix(self.optics, self.render)
        world = world_transform(self.camera['transform'])
        self.assertEqual(project([1, 0, -1], world, matrix, 360, 240)['pixel'],
                         project([1, 0, -20], world, matrix, 360, 240)['pixel'])
        with self.assertRaisesRegex(ValueError, 'no optical field of view'):
            field_of_view(self.optics, self.render)
        self.optics['depth_of_field']['enabled'] = True
        with self.assertRaisesRegex(ValueError, 'orthographic'):
            optical_plan(self.optics, self.render)

    def test_orthographic_scale_must_survive_blender_storage_after_overscan(self):
        smallest_normal = 2.0 ** -126
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=smallest_normal,
                                        shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        self.render.update(width=4, height=16, overscan=4,
                           pixel_aspect=dict(numerator=1, denominator=1))
        for scale in (smallest_normal, .75 * smallest_normal):
            with self.subTest(accepted=scale):
                self.optics['projection']['orthographic_height_m'] = scale
                self.assertEqual(optical_plan(self.optics, self.render)['ortho_scale'], scale)
        # Multiplying this height by the 1:4 aspect and then by 4x overscan
        # yields an exactly representable subnormal. At 1x it rounds to zero.
        smallest_subnormal = 2.0 ** -149
        self.optics['projection']['orthographic_height_m'] = smallest_subnormal
        self.assertEqual(optical_plan(self.optics, self.render)['ortho_scale'], smallest_subnormal)
        for overscan, height in ((1, 1e-300), (1, smallest_subnormal),
                                 (4, 1.5 * smallest_subnormal)):
            with self.subTest(refused_height=height, overscan=overscan):
                self.render['overscan'] = overscan
                self.optics['projection']['orthographic_height_m'] = height
                with self.assertRaisesRegex(ValueError, 'cannot represent ortho_scale after overscan in single precision$'):
                    optical_plan(self.optics, self.render)
        self.render['overscan'] = 1
        self.optics['projection']['orthographic_height_m'] = 5e-324
        with self.assertRaisesRegex(ValueError, 'orthographic gate width must be positive$'):
            optical_plan(self.optics, self.render)

    def test_native_scene_camera_keeps_vertical_projection(self):
        source = dict(projection='perspective', near=.1, far=100,
                      vertical_fov=math.pi / 3, orthographic_height=4)
        before = deepcopy(source)
        result = scene_camera_optics(source)
        self.assertEqual(source, before)
        self.assertAlmostEqual(field_of_view(result, self.render)[1], math.pi / 3)
        source['projection'] = 'orthographic'
        self.assertEqual(scene_camera_optics(source)['projection']['orthographic_height_m'], 4)
        source['unexpected'] = True
        with self.assertRaises(ValueError):
            scene_camera_optics(source)

    def test_fov_edits_derive_focal_without_mutating_source(self):
        before = deepcopy(self.optics)
        edited = with_field_of_view(self.optics, self.render, math.pi / 4)
        self.assertAlmostEqual(field_of_view(edited, self.render)[1], math.pi / 4)
        self.assertEqual(self.optics, before)
        for angle in (0, math.pi, float('nan'), True):
            with self.assertRaises(ValueError):
                with_field_of_view(self.optics, self.render, angle)

    def test_parent_and_rig_offsets_compose_and_cycle_rejected(self):
        camera = self.camera
        pointer = deepcopy(camera['optics'])
        pointer.update(id=camera['id'], kind=camera['kind'], path='camera.json')
        identity = deepcopy(camera['transform'])
        mount = deepcopy(identity); mount['translation'] = [0, 2, 0]
        rig = dict(schema_version=1, kind='camera3d-rig', id='crane', version='1.0.0',
                   metadata=deepcopy(camera['metadata']), nodes=[
                       dict(id='base', parent=None, transform=identity, camera=None),
                       dict(id='mount', parent='base', transform=mount, camera=pointer)])
        parent = deepcopy(identity); parent['translation'] = [3, 0, 0]
        camera['transform']['translation'] = [0, 0, 1]
        result = camera_world(camera, rig=rig, parent_world=world_transform(parent))
        self.assertEqual(result[:3, 3].tolist(), [3., 2., 1.])
        rig['nodes'][0]['parent'] = 'mount'
        with self.assertRaisesRegex(ValueError, 'cycle'):
            camera_world(camera, rig=rig)

    def test_missing_scene_parent_and_invalid_parameters(self):
        self.camera['parent'] = dict(scene=dict(self.camera['optics'], kind='scene3d-scene'), node='vehicle')
        with self.assertRaisesRegex(ValueError, 'scene-parent'):
            camera_world(self.camera)
        for kwargs in [dict(exposure=float('nan')), dict(exposure=33), dict(motion_blur=1),
                       dict(shutter_frames=-1), dict(shutter_frames=True)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                optical_plan(self.optics, self.render, **kwargs)
        self.optics['depth_of_field']['aperture_blades'] = 2
        with self.assertRaisesRegex(ValueError, 'blades'):
            optical_plan(self.optics, self.render)

    def rotation(self, radians):
        self.optics['depth_of_field']['aperture_rotation_rad'] = radians
        return optical_plan(self.optics, self.render)['aperture_rotation']

    def test_aperture_rotation_wraps_into_blender_range(self):
        inside = (0, 0.0, 1, .1, -1.5, 1e-9, math.pi, -math.pi,
                  math.nextafter(math.pi, 0), math.nextafter(-math.pi, 0))
        for angle in inside:
            with self.subTest(unchanged=angle):
                self.assertEqual(self.rotation(angle), angle)
        for angle, expected in ((4.0, 4.0 - 2 * math.pi), (-4.0, 2 * math.pi - 4.0),
                                (2 * math.pi, 0), (-2 * math.pi, 0), (5 * math.pi / 2, math.pi / 2),
                                (math.nextafter(math.pi, 4), -math.pi), (math.nextafter(-math.pi, -4), math.pi)):
            with self.subTest(wrapped=angle):
                self.assertAlmostEqual(self.rotation(angle), expected, places=14)
        for angle in (3 * math.pi, -3 * math.pi, 7, -7, 1e6, -1e6, 1e9, -1e9, 999999999.5):
            with self.subTest(large=angle):
                wrapped = self.rotation(angle)
                self.assertLessEqual(abs(wrapped), math.pi)
                self.assertAlmostEqual(math.sin(wrapped), math.sin(angle), places=14)
                self.assertAlmostEqual(math.cos(wrapped), math.cos(angle), places=14)
                self.assertEqual(self.optics['depth_of_field']['aperture_rotation_rad'], angle)
        for angle in (float('nan'), float('inf'), float('-inf'), True, 1.1e9):
            with self.subTest(refused=angle), self.assertRaises(ValueError):
                self.rotation(angle)

    def test_blender_hard_limits_are_explicit(self):
        cases = (('projection', 'focal_length_mm', 'lens', 1.0),
                 ('projection', 'sensor_width_mm', 'sensor_width', 1.0),
                 ('projection', 'near_clip_m', 'clip_start', 1e-6),
                 ('depth_of_field', 'anamorphic_ratio', 'aperture_ratio', .01))
        for section, field, key, low in cases:
            for value in (low, math.nextafter(low, 1e9), low * 1.5):
                with self.subTest(field=field, accepted=value):
                    optics = deepcopy(self.optics)
                    optics[section][field] = value
                    self.assertEqual(optical_plan(optics, self.render)[key], value)
            for value in (math.nextafter(low, 0), low / 2, 5e-324):
                with self.subTest(field=field, refused=value):
                    optics = deepcopy(self.optics)
                    optics[section][field] = value
                    with self.assertRaisesRegex(ValueError, f'^camera3d Blender supports {field}.* of at least {low:g}$'):
                        optical_plan(optics, self.render)
        for blades in (0, 3, 15, 16, 16.0):
            self.optics['depth_of_field']['aperture_blades'] = blades
            result = optical_plan(self.optics, self.render)['aperture_blades']
            self.assertEqual(result, blades)
            self.assertIs(type(result), int)
        for blades in (17, 17.0, 32):
            self.optics['depth_of_field']['aperture_blades'] = blades
            with self.subTest(blades=blades), self.assertRaisesRegex(ValueError, 'supports aperture_blades of at most 16$'):
                optical_plan(self.optics, self.render)

    def test_blender_limits_apply_to_the_value_blender_receives(self):
        projection = self.optics['projection']
        projection['sensor_width_mm'] = .5
        self.render.update(overscan=2, max_pixels=360 * 240 * 4)
        self.assertEqual(optical_plan(self.optics, self.render)['sensor_width'], 1.0)
        self.render['overscan'] = 1
        projection['sensor_fit'] = 'vertical'  # The width follows the sensor height.
        self.assertGreater(optical_plan(self.optics, self.render)['sensor_width'], 1)
        projection.update(sensor_width_mm=36, sensor_height_mm=.5)
        with self.assertRaisesRegex(ValueError, 'after fit and overscan of at least 1$'):
            optical_plan(self.optics, self.render)
        projection['sensor_height_mm'] = 5e-324
        self.render.update(width=120, height=360)
        with self.assertRaisesRegex(ValueError, 'after fit and overscan of at least 1$'):
            optical_plan(self.optics, self.render)
        projection.update(sensor_fit='horizontal', sensor_width_mm=5e-324)
        self.render.update(width=360, height=120)
        with self.assertRaisesRegex(ValueError, 'after fit and overscan of at least 1$'):
            optical_plan(self.optics, self.render)
        # No lens or sensor reaches an orthographic Blender camera.
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=.001,
                                        shift_x=0, shift_y=0, near_clip_m=1e-6, far_clip_m=100)
        self.assertIsNone(optical_plan(self.optics, self.render)['lens'])
        self.optics['projection']['near_clip_m'] = 9e-7
        with self.assertRaisesRegex(ValueError, 'near_clip_m of at least 1e-06$'):
            optical_plan(self.optics, self.render)

    def test_live_blender_limit_error_names_setting_and_range(self):
        limits = SimpleNamespace(hard_min=4, hard_max=65536)
        owner = SimpleNamespace(bl_rna=SimpleNamespace(properties={'resolution_x': limits}))
        for value in (4, 65536):
            _preflight(owner, 'resolution_x', value)
        for value in (3, 65537):
            with self.assertRaisesRegex(ValueError, '^camera3d Blender supports resolution_x from 4 to 65536$'):
                _preflight(owner, 'resolution_x', value)

    @unittest.skipUnless(os.environ.get('HATCH_CAMERA3D_BLENDER_TEST') == '1', 'explicit actual Blender optical acceptance gate')
    def test_actual_blender_optical_acceptance(self):
        from rig_blender import find_blender
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(os.environ['HATCH_CAMERA_EVIDENCE']) if os.environ.get('HATCH_CAMERA_EVIDENCE') else Path(temp) / 'evidence'
            command = [find_blender(), '--background', '--factory-startup', '--disable-autoexec',
                       '--python-exit-code', '1', '--python', str(ROOT / 'scripts/verify_camera3d_optics.py'),
                       '--', '--destination', str(destination)]
            env = dict(os.environ)
            env['HATCH_CAMERA_TEST_SITE'] = os.environ.get('HATCH_CAMERA_TEST_SITE') or str(Path(__import__('jsonschema').__file__).parent.parent)
            result = subprocess.run(command, capture_output=True, text=True, timeout=180, env=env)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-12000:])
            evidence = json.loads((destination / 'acceptance.json').read_text())
            self.assertTrue(evidence['ok'], evidence)
            self.assertLess(evidence['maximum_projection_error'], 2e-5)
            self.assertTrue(evidence['saved_and_reopened'])
            self.assertGreater(evidence['dof_pixel_difference'], .01)

    # Defined only where it can run, so it never adds a skipped test.
    if os.environ.get('HATCH_CAMERA3D_BLENDER_TEST') == '1':
        def test_actual_blender_applies_a_camera_without_jsonschema(self):
            from rig_blender import find_blender
            program = '''
import json, sys
from pathlib import Path
sys.modules['jsonschema'] = None  # absent even if this Blender has an extra site directory
root = Path(sys.argv[sys.argv.index('--') + 1])
sys.path.insert(0, str(root / 'scripts'))
import bpy
from camera3d_blender import apply_camera, camera_world
load = lambda name: json.loads((root / 'examples/camera3d' / name).read_text())
optics, render = load('optics.json'), load('render.json')
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
world = camera_world(load('main-camera.json'))
camera = apply_camera(scene, optics, render, world_matrix=world)
assert scene.camera == camera
assert abs(camera.data.lens - optics['projection']['focal_length_mm']) < 1e-4
optics['projection']['focal_length_mm'] = True
try:
    apply_camera(scene, optics, render, world_matrix=world)
except ValueError as exc:
    assert 'camera3d schema' in str(exc), exc
else:
    raise AssertionError('invalid optics were applied')
print('CAMERA3D_WITHOUT_JSONSCHEMA_OK')
'''
            with tempfile.TemporaryDirectory() as temp:
                script = Path(temp) / 'check.py'
                script.write_text(program, encoding='utf-8')
                result = subprocess.run([find_blender(), '--background', '--factory-startup', '--disable-autoexec',
                                         '--python-exit-code', '1', '--python', str(script), '--', str(ROOT)],
                                        capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-12000:])
            self.assertIn('CAMERA3D_WITHOUT_JSONSCHEMA_OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
