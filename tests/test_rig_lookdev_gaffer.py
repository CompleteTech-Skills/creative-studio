"""Gaffer rigs checked from the emitted documents, not from the module's own math."""
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from lookdev_contracts import Registry, check_compatibility, definitions, validate_resource
from lookdev_gaffer_presets import CONTRAST_RATIOS, STYLES, gaffer_rig, kelvin_to_linear_srgb
from rig_errors import RigError
from rig_math import qmatrix

ROOT = Path(__file__).resolve().parents[1]
PROP = ((-0.1, 0.0, -0.05), (0.1, 0.2, 0.05))
CHARACTER = ((3.7, 0.0, -2.3), (4.3, 2.0, -1.7))
FLAT = ((-1.0, 0.0, -1.0), (1.0, 0.0, 1.0))
RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])


def documents(result):
    """Light documents by role, plus the rig, decoded from the emitted bytes."""
    values = [json.loads(payload) for payload in result['files'].values()]
    return {value['tags'][1]: value for value in values if value['kind'] == 'light3d'}, values[-1]


def frame(light):
    """Center, right, up and facing direction of one light in the world."""
    axes = qmatrix(light['transform']['rotation_xyzw'])
    return np.array(light['transform']['translation_meters']), axes[:, 0], axes[:, 1], -axes[:, 2]


def corners(light):
    center, right, up, _ = frame(light)
    width, height = light['area_size_meters']
    return [center + a*width/2*right + b*height/2*up for a in (-1, 1) for b in (-1, 1)]


def irradiance(light, point, steps=80):
    """Luminance-weighted irradiance on a meter at ``point`` facing the light.

    Sums a Lambertian emitter's patches, so it shares nothing with the closed form.
    """
    center, right, up, facing = frame(light)
    width, height = light['area_size_meters']
    offsets = (np.arange(steps) + 0.5) / steps - 0.5
    a, b = np.meshgrid(offsets*width, offsets*height)
    ray = np.asarray(point) - (center + a[..., None]*right + b[..., None]*up)
    squared = (ray**2).sum(-1)
    cosine = np.clip(ray @ facing / np.sqrt(squared), 0, None)
    meter = center - np.asarray(point)
    incidence = np.clip(-ray @ (meter / np.linalg.norm(meter)) / np.sqrt(squared), 0, None)
    luminance = float(np.dot((0.2126, 0.7152, 0.0722), light['color']['value']))
    return light['intensity']['value'] * luminance / math.pi * float((cosine*incidence/squared).mean())


def subject_center(bounds):
    return (np.array(bounds[0]) + np.array(bounds[1])) / 2


class GafferRigTests(unittest.TestCase):
    def assertRejected(self, code, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            gaffer_rig(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code)

    def test_every_style_and_ratio_is_a_complete_valid_rig(self):
        self.assertEqual(set(STYLES), {'three_point_neutral', 'rembrandt_dramatic', 'butterfly_beauty',
                                       'rim_silhouette', 'product_cyclorama'})
        self.assertEqual(set(CONTRAST_RATIOS), {'2:1', '4:1', '8:1'})
        for style in STYLES:
            for ratio in CONTRAST_RATIOS:
                for bounds in (PROP, CHARACTER, FLAT):
                    with self.subTest(style=style, ratio=ratio, bounds=bounds):
                        result = gaffer_rig(bounds, style, contrast_ratio=ratio)
                        registry = Registry(list(result['files'].items()))
                        rig = registry.get(result['rig'])
                        self.assertEqual(rig['kind'], 'lighting-rig3d')
                        lights = [registry.get(reference) for reference in rig['lights']]
                        roles = {'key', 'fill', 'rim'}
                        if style == 'product_cyclorama':
                            roles |= {'backdrop-left', 'backdrop-right'}
                        self.assertEqual([light['tags'][1] for light in lights], [item['role'] for item in result['lights']])
                        self.assertEqual({light['tags'][1] for light in lights}, roles)
                        for light in lights:
                            self.assertEqual(check_compatibility(light, {'light-area', 'shadows'})['status'], 'compatible')

    def test_doubling_the_bounds_doubles_distance_and_keeps_illuminance(self):
        for style in STYLES:
            for bounds in (PROP, CHARACTER, FLAT):
                doubled = tuple(tuple(2*value for value in corner) for corner in bounds)
                small, _ = documents(gaffer_rig(bounds, style, camera_azimuth_radians=0.4))
                large, _ = documents(gaffer_rig(doubled, style, camera_azimuth_radians=0.4))
                for role in small:
                    with self.subTest(style=style, bounds=bounds, role=role):
                        near, far = frame(small[role])[0], frame(large[role])[0]
                        np.testing.assert_allclose(far - subject_center(doubled),
                                                   2*(near - subject_center(bounds)), atol=3e-9)
                        self.assertAlmostEqual(large[role]['intensity']['value'] / small[role]['intensity']['value'], 4, places=6)
                        for a, b in zip(small[role]['area_size_meters'], large[role]['area_size_meters']):
                            self.assertAlmostEqual(b / a, 2, places=9)
                        target = next(item['aim_meters'] for item in gaffer_rig(bounds, style, camera_azimuth_radians=0.4)['lights']
                                      if item['role'] == role)
                        self.assertAlmostEqual(irradiance(large[role], 2*np.array(target))
                                               / irradiance(small[role], target), 1, places=6)

    def test_documents_deliver_the_requested_irradiance_and_contrast(self):
        for style in STYLES:
            for ratio, value in CONTRAST_RATIOS.items():
                result = gaffer_rig(CHARACTER, style, contrast_ratio=ratio, key_irradiance=5.0)
                lights, _ = documents(result)
                measured = {item['role']: irradiance(lights[item['role']], item['aim_meters']) for item in result['lights']}
                with self.subTest(style=style, ratio=ratio):
                    self.assertAlmostEqual(measured['key'], 5.0, places=3)
                    self.assertAlmostEqual(measured['key'] / measured['fill'], value, places=3)
                    for item in result['lights']:
                        self.assertAlmostEqual(measured[item['role']], item['irradiance_watts_per_square_meter'], places=3)

    def test_contrast_survives_a_temperature_change(self):
        lights, _ = documents(gaffer_rig(CHARACTER, 'three_point_neutral', contrast_ratio='4:1',
                                         temperatures={'key': 2700, 'fill': 10000}))
        center = subject_center(CHARACTER)
        self.assertAlmostEqual(irradiance(lights['key'], center) / irradiance(lights['fill'], center), 4, places=3)
        self.assertGreater(lights['key']['color']['value'][0], lights['key']['color']['value'][2])
        self.assertLess(lights['fill']['color']['value'][0], lights['fill']['color']['value'][2])

    def test_temperature_is_applied_only_once(self):
        for style in STYLES:
            for light in documents(gaffer_rig(PROP, style))[0].values():
                self.assertNotIn('temperature_kelvin', light)
                self.assertEqual(light['color']['encoding'], 'linear-srgb')

    def test_kelvin_matches_published_planckian_chromaticities(self):
        for kelvin, expected in ((2700, (0.4599, 0.4106)), (2856, (0.4476, 0.4074)), (4000, (0.3805, 0.3768)),
                                 (6500, (0.3135, 0.3237)), (10000, (0.2807, 0.2884))):
            rgb = kelvin_to_linear_srgb(kelvin)
            self.assertEqual(max(rgb), 1)
            self.assertGreaterEqual(min(rgb), 0)
            xyz = RGB_TO_XYZ @ rgb
            for observed, wanted in zip(xyz[:2] / xyz.sum(), expected):
                self.assertAlmostEqual(observed, wanted, delta=5e-4, msg=str(kelvin))
        for value in (2699.9, 10000.1, math.nan, math.inf, True, '5600', None):
            with self.subTest(value=value), self.assertRaises(RigError):
                kelvin_to_linear_srgb(value)

    def test_subject_lights_face_the_center_from_outside_and_clear_the_floor(self):
        for style in STYLES:
            for bounds in (PROP, CHARACTER, FLAT):
                radius = math.dist(*bounds) / 2
                result = gaffer_rig(bounds, style)
                lights, _ = documents(result)
                for role, light in lights.items():
                    with self.subTest(style=style, bounds=bounds, role=role):
                        self.assertGreater(min(corner[1] for corner in corners(light)), bounds[0][1])
                        center, _, up, facing = frame(light)
                        self.assertGreater(up[1], 0)
                        if role.startswith('backdrop'):
                            continue
                        toward = subject_center(bounds) - center
                        self.assertGreater(np.linalg.norm(toward), radius)
                        self.assertAlmostEqual(float(facing @ toward / np.linalg.norm(toward)), 1, places=9)

    def test_subject_lights_match_their_style_in_the_camera_frame(self):
        expected = {
            'three_point_neutral': {'key': (-45, 35), 'fill': (50, 15), 'rim': (155, 45)},
            'rembrandt_dramatic': {'key': (-45, 45), 'fill': (45, 10), 'rim': (150, 40)},
            'butterfly_beauty': {'key': (0, 50), 'fill': (0, -20), 'rim': (180, 55)},
            'rim_silhouette': {'key': (-145, 25), 'fill': (30, 20), 'rim': (145, 25)},
            'product_cyclorama': {'key': (-40, 45), 'fill': (50, 20), 'rim': (180, 60)},
        }
        self.assertEqual(set(expected), set(STYLES))
        camera = math.radians(37)
        center = subject_center(CHARACTER)
        # This standing box has room for the nominal elevations of all styles.
        for style, roles in expected.items():
            lights, _ = documents(gaffer_rig(CHARACTER, style, camera_azimuth_radians=camera))
            for role, (azimuth, elevation) in roles.items():
                with self.subTest(style=style, role=role):
                    x, y, z = frame(lights[role])[0] - center
                    relative_azimuth = math.degrees(math.atan2(x, z) - camera)
                    observed_elevation = math.degrees(math.atan2(y, math.hypot(x, z)))
                    self.assertAlmostEqual(math.remainder(relative_azimuth - azimuth, 360), 0, places=6)
                    self.assertAlmostEqual(observed_elevation, elevation, places=6)

    def test_butterfly_fill_height_depends_on_floor_clearance(self):
        cube = ((-1.0, 0.0, -1.0), (1.0, 2.0, 1.0))
        for bounds, elevation, raised in ((CHARACTER, -20, False), (PROP, -13.502, True),
                                          (cube, -10.124, True), (FLAT, 10.650, True)):
            with self.subTest(bounds=bounds):
                radius = math.dist(*bounds) / 2
                result = gaffer_rig(bounds, 'butterfly_beauty')
                lights, _ = documents(result)
                fill = lights['fill']
                x, y, z = frame(fill)[0] - subject_center(bounds)
                self.assertAlmostEqual(math.degrees(math.atan2(y, math.hypot(x, z))), elevation, places=3)
                self.assertAlmostEqual(math.hypot(x, y, z) / radius, 1.6, places=7)
                np.testing.assert_allclose(np.array(fill['area_size_meters']) / radius, (1.6, 0.5), rtol=0, atol=1e-9)
                clearance = (min(corner[1] for corner in corners(fill)) - bounds[0][1]) / radius
                if raised:
                    self.assertAlmostEqual(clearance, 0.05, places=7)
                else:
                    self.assertGreater(clearance, 0.05)
                self.assertEqual({item['role']: item['raised_to_clear_floor'] for item in result['lights']},
                                 {'key': False, 'fill': raised, 'rim': False})

    def test_cyclorama_lights_reach_the_backdrop_and_miss_the_subject(self):
        azimuth = 1.1
        result = gaffer_rig(CHARACTER, 'product_cyclorama', camera_azimuth_radians=azimuth)
        lights, _ = documents(result)
        center, radius = subject_center(CHARACTER), math.dist(*CHARACTER) / 2
        wall, normal = np.array(result['backdrop']['center_meters']), np.array(result['backdrop']['normal'])
        np.testing.assert_allclose(normal, (math.sin(azimuth), 0, math.cos(azimuth)), atol=1e-12)
        self.assertLess(float((wall - center) @ normal), -radius)
        for item in result['lights'][3:]:
            position, _, _, facing = frame(lights[item['role']])
            # The nearest point of the bounding sphere is still behind the emitter.
            self.assertLess(float((center - position) @ facing) + radius, 0)
            self.assertAlmostEqual(float((np.array(item['aim_meters']) - wall) @ normal), 0, places=9)
            self.assertGreater(float((position - wall) @ normal), 0)
        for style in set(STYLES) - {'product_cyclorama'}:
            self.assertIsNone(gaffer_rig(PROP, style)['backdrop'])

    def test_camera_azimuth_turns_the_rig_about_the_subject(self):
        front, _ = documents(gaffer_rig(CHARACTER, 'three_point_neutral'))
        side, _ = documents(gaffer_rig(CHARACTER, 'three_point_neutral', camera_azimuth_radians=math.pi/2))
        center = subject_center(CHARACTER)
        # From the +Z side camera left is -X; from the +X side it is +Z.
        self.assertLess(front['key']['transform']['translation_meters'][0], center[0])
        for role in front:
            x, y, z = np.array(front[role]['transform']['translation_meters']) - center
            turned = np.array(side[role]['transform']['translation_meters']) - center
            np.testing.assert_allclose(turned, (z, y, -x), atol=1e-8)
        whole_turn = documents(gaffer_rig(CHARACTER, 'three_point_neutral', camera_azimuth_radians=2*math.pi))[0]
        self.assertEqual(whole_turn, front)

    def test_output_is_repeatable_and_rigs_share_a_registry(self):
        first = gaffer_rig(PROP, 'rembrandt_dramatic')
        same = gaffer_rig([[-0.1, -0.0, -0.05], [0.1, 0.2, 0.05]], 'rembrandt_dramatic', contrast_ratio='8:1')
        self.assertEqual(first, same)
        others = [gaffer_rig(CHARACTER, 'rembrandt_dramatic'), gaffer_rig(PROP, 'rembrandt_dramatic', contrast_ratio='2:1'),
                  gaffer_rig(PROP, 'rembrandt_dramatic', temperatures={'key': 3000}),
                  gaffer_rig(PROP, 'rembrandt_dramatic', camera_azimuth_radians=1),
                  gaffer_rig(PROP, 'rembrandt_dramatic', key_irradiance=1)]
        entries = [entry for result in (first, *others) for entry in result['files'].items()]
        registry = Registry(entries)
        for result in (first, *others):
            self.assertEqual(len(registry.get(result['rig'])['lights']), 3)

    def test_color_management_is_valid_in_a_look(self):
        from jsonschema import Draft202012Validator
        schema = definitions()['look3d']['properties']['color_management']
        value = gaffer_rig(PROP, 'product_cyclorama')['color_management']
        Draft202012Validator(schema).validate(value)
        self.assertEqual(value['tone_mapping'], 'agx')

    def test_bad_requests_are_rejected(self):
        for bounds in (None, (), PROP[0], (PROP[1], PROP[0]), ((0, 0, 0), (0, 0, 0)), ((0, 0), (1, 1)),
                       ((0, 0, 0), (1e-4, 0, 0)), ((0, 0, 0), (1e4, 1, 1)), ((2e6, 0, 0), (2e6 + 1, 1, 1)),
                       {'minimum': [0, 0, 0], 'maximum': [1, 1, 1]}, 'ab', ('abc', 'def')):
            with self.subTest(bounds=bounds), self.assertRaises(RigError):
                gaffer_rig(bounds, 'three_point_neutral')
        for bad in (math.nan, math.inf, True, '1', None, 10**400):
            with self.subTest(bad=repr(bad)[:20]):
                self.assertRejected('GAFFER_VALUE', ((0, 0, 0), (1, bad, 1)), 'three_point_neutral')
                self.assertRejected('GAFFER_VALUE', PROP, 'three_point_neutral', camera_azimuth_radians=bad)
                self.assertRejected('GAFFER_VALUE', PROP, 'three_point_neutral', key_irradiance=bad)
        for value in (0, -1):
            self.assertRejected('GAFFER_VALUE', PROP, 'three_point_neutral', key_irradiance=value)
        self.assertRejected('GAFFER_POWER', ((0, 0, 0), (900, 900, 900)), 'three_point_neutral', key_irradiance=1e6)
        for style in ('unknown', None, ['three_point_neutral']):
            self.assertRejected('GAFFER_STYLE', PROP, style)
        for ratio in ('3:1', 4, True, ['4:1']):
            self.assertRejected('GAFFER_RATIO', PROP, 'three_point_neutral', contrast_ratio=ratio)
        self.assertRejected('GAFFER_ROLE', PROP, 'three_point_neutral', temperatures={'backdrop-left': 5600})
        self.assertRejected('GAFFER_ROLE', PROP, 'three_point_neutral', temperatures=[('key', 5600)])
        self.assertRejected('GAFFER_KELVIN', PROP, 'three_point_neutral', temperatures={'key': 2000})

    def test_extreme_accepted_sizes_stay_valid(self):
        for bounds in (((0, 0, 0), (2e-3, 0, 0)), ((999999, 0, -1e6), (1e6, 2e-3, -999999.5)), ((-500, 0, -500), (500, 900, 500))):
            for style in STYLES:
                for light in documents(gaffer_rig(bounds, style))[0].values():
                    validate_resource(light)

    def test_command_writes_exact_documents_to_a_new_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'rig'
            command = [sys.executable, str(ROOT / 'scripts/lookdev_gaffer_presets.py'), '--min', '-0.1', '0', '-0.05',
                       '--max', '0.1', '0.2', '0.05', '--style', 'product_cyclorama', '--ratio', '4:1',
                       '--camera-azimuth-degrees', '30', '--output', str(output)]
            done = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads(done.stdout)
            expected = gaffer_rig(PROP, 'product_cyclorama', contrast_ratio='4:1', camera_azimuth_radians=math.radians(30))
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, expected['files'])
            self.assertEqual(report['rig'], expected['rig'])
            again = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(again.returncode, 2)
            self.assertEqual(json.loads(again.stderr)['error']['code'], 'GAFFER_IO')

    def test_guide_command_works_without_an_output_parent(self):
        guide = (ROOT / 'references/lookdev-gaffer.md').read_text(encoding='utf-8')
        example = guide.split('```bash\n', 1)[1].split('```', 1)[0]
        command = shlex.split(example.replace('\\\n', ''))
        self.assertEqual(command[:2], ['python', 'scripts/lookdev_gaffer_presets.py'])
        output = Path(command[command.index('--output') + 1])
        self.assertFalse(output.is_absolute())
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([sys.executable, str(ROOT / command[1]), *command[2:]],
                                  cwd=folder, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads(done.stdout)
            self.assertTrue(report['ok'])
            self.assertEqual({path.name for path in (Path(folder) / output).iterdir()}, set(report['files']))

    def test_command_accepts_negative_scientific_notation(self):
        bounds = ((-0.003, -0.003, -0.003), (-0.001, -0.001, -0.001))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'rig'
            command = [sys.executable, str(ROOT / 'scripts/lookdev_gaffer_presets.py'),
                       '--min', '-3e-3', '-3.e-3', '-.3E-2', '--max', '-1.E-3', '-.1e-2', '-1e-3',
                       '--style', 'three_point_neutral', '--camera-azimuth-degrees', '-3e+1', '--output', str(output)]
            done = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            expected = gaffer_rig(bounds, 'three_point_neutral', camera_azimuth_radians=math.radians(-30))
            self.assertEqual(json.loads(done.stdout)['rig'], expected['rig'])
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, expected['files'])

    def test_import_needs_only_the_standard_library(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import lookdev_gaffer_presets; '
                'assert not {"numpy", "jsonschema", "PIL", "bpy"} & set(sys.modules)')
        subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts')], check=True, timeout=60)


if __name__ == '__main__':
    unittest.main()
