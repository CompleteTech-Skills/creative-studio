import contextlib
import importlib.metadata
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_doctor


class StudioDoctorTests(unittest.TestCase):
    def setUp(self):
        self.rig = {'packages': {'Pillow': '10.2', 'numpy': None, 'jsonschema': None,
                                'pygltflib': None, 'playwright': None},
                    'ffmpeg': '/private/bin/ffmpeg', 'node': None,
                    'blender': None, 'khronos_validator': False}
        self.patchers = [mock.patch.object(studio_doctor.rig_doctor, 'doctor', return_value=self.rig),
                         mock.patch.object(studio_doctor.importlib.metadata, 'version', side_effect=importlib.metadata.PackageNotFoundError),
                         mock.patch.object(studio_doctor.shutil, 'which', side_effect=lambda name: '/private/bin/ffprobe' if name == 'ffprobe' else None)]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_2d_only_json_and_hints(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(studio_doctor.main(['--json']), 0)
        report = json.loads(out.getvalue())
        self.assertTrue(report['core_available'])
        self.assertFalse(report['packages']['cadquery']['available'])
        self.assertFalse(report['tools']['openscad']['available'])
        self.assertTrue(report['tools']['openscad']['hint'])
        self.assertEqual(report['tools']['ffmpeg']['version_check'], 'not_run')
        self.assertNotIn('/private/', out.getvalue())
        self.assertFalse(report['rendering_verified'])
        for name in ('cadquery', 'build123d', 'OCP', 'manifold3d', 'pxr'):
            self.assertIn(name, report['packages'])
        for name in ('blender', 'openscad', 'freecadcmd', 'usdchecker', 'node', 'khronos_validator', 'ffprobe'):
            self.assertIn(name, report['tools'])

    def test_failed_blender_probe_is_distinct_from_discovery(self):
        self.rig['blender'] = '/private/bin/blender'
        with mock.patch.object(studio_doctor.subprocess, 'run', side_effect=subprocess.TimeoutExpired('blender', 5)):
            report = studio_doctor.inventory()
        self.assertTrue(report['tools']['blender']['available'])
        self.assertEqual(report['tools']['blender']['version_check'], 'failed')
        self.assertTrue(report['core_available'])
        self.assertNotIn('/private/', json.dumps(report))

    def test_missing_core_dependency_fails_and_human_output_has_hint(self):
        self.rig['packages']['Pillow'] = None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(studio_doctor.main([]), 1)
        self.assertIn('Pillow', out.getvalue())
        self.assertIn('install', out.getvalue().lower())
        self.assertNotIn('/private/', out.getvalue())

    def test_successful_blender_probe(self):
        self.rig['blender'] = '/private/bin/blender'
        with mock.patch.object(studio_doctor.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'Blender 4.5.3\n', '')):
            item = studio_doctor.inventory()['tools']['blender']
        self.assertEqual(item['version_check'], 'passed')
        self.assertEqual(item['version'], '4.5.3')


if __name__ == '__main__':
    unittest.main()
