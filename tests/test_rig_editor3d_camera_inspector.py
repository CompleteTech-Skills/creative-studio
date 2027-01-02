"""Offline authored-camera inspection and optics editing contracts."""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_contracts
import editor3d_camera_inspector as inspector


class CameraInspectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        examples = ROOT / 'examples/camera3d'
        for name in ('main-camera.json', 'optics.json', 'render.json', 'registry.json'):
            shutil.copyfile(examples / name, self.root / name)
        self.camera = json.loads((self.root / 'main-camera.json').read_text())
        self.optics = json.loads((self.root / 'optics.json').read_text())
        self.render = json.loads((self.root / 'render.json').read_text())

    def tearDown(self):
        self.temp.cleanup()

    def inspect(self, landmarks=None, **kwargs):
        return inspector.inspect_camera(self.root, self.camera, self.render,
                                        landmarks or {'center': [0, 0, -5]}, **kwargs)

    def install_optics(self, optics):
        payload = camera3d_contracts.canonical_bytes(optics)
        (self.root / 'optics.json').write_bytes(payload)
        self.camera['optics']['sha256'] = hashlib.sha256(payload).hexdigest()

    def test_focal_length_edit_changes_framing_and_preserves_originals(self):
        camera_before = deepcopy(self.camera)
        optics_before = deepcopy(self.optics)
        camera_bytes_before = (self.root / 'main-camera.json').read_bytes()
        optics_bytes_before = (self.root / 'optics.json').read_bytes()
        baseline = self.inspect({'off-axis': [1, 0, -5]})
        edited = self.inspect({'off-axis': [1, 0, -5]}, optics_edit={'id': 'optics-wide', 'version': '1.0.0',
                                           'projection': {'focal_length_mm': 25}})
        self.assertNotEqual(baseline['landmarks']['off-axis']['pixel'],
                            edited['landmarks']['off-axis']['pixel'])
        self.assertEqual(self.camera, camera_before)
        self.assertEqual(self.optics, optics_before)
        self.assertEqual((self.root / 'main-camera.json').read_bytes(), camera_bytes_before)
        self.assertEqual((self.root / 'optics.json').read_bytes(), optics_bytes_before)
        self.assertEqual(edited['optics']['id'], 'optics-wide')
        self.assertEqual(edited['optics']['projection']['focal_length_mm'], 25)
        restored = json.loads(camera3d_contracts.canonical_bytes(edited['optics']))
        self.assertEqual(camera3d_contracts.validate(restored, 'optics'), restored)

    def test_orthographic_size_and_shifted_gate_project_landmarks(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=4,
            shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        self.install_optics(self.optics)
        baseline = self.inspect({'point': [1, 0, -5]})
        larger = self.inspect({'point': [1, 0, -5]}, optics_edit={
            'id': 'optics-large', 'version': '1.0.0', 'projection': {'orthographic_height_m': 8}})
        self.assertNotEqual(baseline['landmarks']['point']['pixel'],
                            larger['landmarks']['point']['pixel'])
        shifted = self.inspect({'point': [0, 0, -5]}, optics_edit={
            'id': 'optics-shift', 'version': '1.0.0', 'projection': {'shift_x': .2, 'shift_y': -.1}})
        self.assertNotEqual(baseline['landmarks']['point']['pixel'],
                            shifted['landmarks']['point']['pixel'])
        self.assertIsNone(shifted['field_of_view_radians'])

    def test_parent_transform_affects_authored_view_not_viewport(self):
        baseline = self.inspect({'point': [0, 0, -5]}, viewport={'pan': [3, 9], 'zoom': 2})
        moved = self.inspect({'point': [0, 0, -5]}, parent_world=[
            [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            viewport={'pan': [-500, 22], 'zoom': .25})
        self.assertNotEqual(baseline['landmarks']['point']['pixel'],
                            moved['landmarks']['point']['pixel'])
        self.assertEqual(baseline['viewport'], {'pan': [3, 9], 'zoom': 2})
        self.assertEqual(moved['viewport'], {'pan': [-500, 22], 'zoom': .25})

    def test_declared_parent_requires_evaluated_transform_and_controls_are_explained(self):
        self.camera['parent'] = {'scene': {'id': 'scene', 'version': '1.0.0',
            'path': 'scene.json', 'sha256': '0' * 64, 'kind': 'scene3d-scene'},
            'node': 'mount'}
        with self.assertRaisesRegex(ValueError, 'scene-parent'):
            self.inspect({'p': [0, 0, -2]})
        result = self.inspect({'p': [0, 0, -2]}, parent_world=[
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.assertTrue(result['controls']['field_of_view'])
        self.assertIn('depth_of_field_preview', result['unavailable'])

    def test_orthographic_unavailable_controls_have_reasons(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=4,
            shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        self.install_optics(self.optics)
        result = self.inspect()
        self.assertFalse(result['controls']['field_of_view'])
        self.assertIn('field_of_view', result['unavailable'])
        self.assertIn('sensor_fit', result['unavailable'])

    def test_stale_dependency_and_invalid_clip_planes_are_rejected(self):
        (self.root / 'optics.json').write_text((self.root / 'optics.json').read_text() + ' ')
        with self.assertRaises(ValueError):
            self.inspect()
        self.optics['projection']['far_clip_m'] = self.optics['projection']['near_clip_m']
        self.install_optics(self.optics)
        with self.assertRaises(ValueError):
            self.inspect({'p': [0, 0, -2]}, optics_edit={
                'id': 'optics-bad', 'version': '1.0.0',
                'projection': {'near_clip_m': 2, 'far_clip_m': 2}})


if __name__ == '__main__':
    unittest.main()
