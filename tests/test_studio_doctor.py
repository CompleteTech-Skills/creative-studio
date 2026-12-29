import contextlib
import importlib.metadata
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_doctor


class DiscoveryTests(unittest.TestCase):
    node = shutil.which("node")

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {
            'HATCH_BLENDER': '', 'HATCH_GLTF_VALIDATOR_ROOT': ''}))
        self.enterContext(mock.patch.object(studio_doctor.shutil, 'which', return_value=None))
        script = self.root / 'scripts' / 'rig_doctor.py'
        self.enterContext(mock.patch.object(studio_doctor.rig_doctor, '__file__', str(script)))

    def test_freecad_command_spellings(self):
        for name in ("freecadcmd", "FreeCADCmd", None):
            with self.subTest(name=name):
                studio_doctor.shutil.which.side_effect = {name: name}.get
                item = studio_doctor.inventory()["tools"]["freecadcmd"]
                self.assertEqual(item["available"], name is not None)
                if name:
                    self.assertIsNone(item["hint"])
                else:
                    self.assertIn("freecadcmd", item["hint"])

    def test_bare_blender_override_probes_local_file(self):
        os.environ['HATCH_BLENDER'] = 'blender'
        with contextlib.chdir(self.root):
            local = Path.cwd() / 'blender'
            local.touch()
            result = subprocess.CompletedProcess([], 0, 'Blender 4.5.3\n', '')
            with mock.patch.object(studio_doctor.subprocess, 'run', return_value=result) as probe:
                studio_doctor.inventory()
        probe.assert_called_once()
        self.assertEqual(probe.call_args.args[0], [str(local), '--version'])

    def test_stale_blender_override_is_missing_and_not_probed(self):
        os.environ['HATCH_BLENDER'] = str(self.root / 'removed-blender')
        with mock.patch.object(studio_doctor.subprocess, 'run', side_effect=FileNotFoundError) as probe:
            item = studio_doctor.inventory()['tools']['blender']
        self.assertFalse(item['available'])
        self.assertEqual(item['version_check'], 'not_run')
        self.assertIn('HATCH_BLENDER', item['hint'])
        probe.assert_not_called()

    def test_empty_validator_override_uses_missing_default(self):
        item = studio_doctor.inventory()['tools']['khronos_validator']
        self.assertFalse(item['available'])
        self.assertTrue(item['hint'])
        package = self.root / 'tools/rig/node_modules/gltf-validator/package.json'
        package.parent.mkdir(parents=True)
        package.write_text('{"name": "gltf-validator"}', encoding='utf-8')
        self.assertTrue(studio_doctor.inventory()['tools']['khronos_validator']['available'])

    def test_relative_validator_override_uses_adapter_directory(self):
        (self.root / "scripts").mkdir()
        relative = "tools/rig/node_modules/gltf-validator"
        package = self.root / relative
        package.mkdir(parents=True)
        (package / "package.json").write_text('{"name": "gltf-validator"}', encoding="utf-8")
        with contextlib.chdir(self.root):
            for prefix, expected in (("../", True), ("./", False)):
                with self.subTest(prefix=prefix):
                    os.environ["HATCH_GLTF_VALIDATOR_ROOT"] = prefix + relative
                    item = studio_doctor.inventory()["tools"]["khronos_validator"]
                    self.assertEqual(item["available"], expected)
                    self.assertEqual(item["hint"] is None, expected)

    def test_bare_validator_requests_ignore_working_directory(self):
        (self.root / "scripts").mkdir()
        studio_doctor.shutil.which.side_effect = {"node": self.node}.get
        with contextlib.chdir(self.root), mock.patch.dict(os.environ, NODE_PATH=""):
            for request in ("tools/rig/node_modules/gltf-validator", "local-validator"):
                with self.subTest(request=request):
                    package = self.root / request
                    package.mkdir(parents=True)
                    (package / "package.json").write_text('{"name":"gltf-validator"}', encoding="utf-8")
                    os.environ["HATCH_GLTF_VALIDATOR_ROOT"] = request
                    item = studio_doctor.inventory()["tools"]["khronos_validator"]
                    self.assertFalse(item["available"])
                    self.assertTrue(item["hint"])

    @unittest.skipUnless(node, "Node is required for module resolution")
    def test_bare_validator_package_resolves_from_adapter_without_loading(self):
        package = self.root / "scripts/node_modules/local-validator"
        package.mkdir(parents=True)
        (package / "package.json").write_text(
            '{"name":"gltf-validator","main":"lib/main.js"}', encoding="utf-8")
        (package / "lib").mkdir()
        (package / "lib/main.js").write_text('throw Error("unexpected load")', encoding="utf-8")
        studio_doctor.shutil.which.side_effect = {"node": self.node}.get
        os.environ["HATCH_GLTF_VALIDATOR_ROOT"] = "local-validator"
        with contextlib.chdir(self.root):
            item = studio_doctor.inventory()["tools"]["khronos_validator"]
        self.assertTrue(item["available"])
        self.assertIsNone(item["hint"])

    def test_validator_override_requires_validator_metadata(self):
        os.environ['HATCH_GLTF_VALIDATOR_ROOT'] = str(self.root)
        package = self.root / 'package.json'
        for content in (None, 'invalid', '{"name": "another-package"}'):
            with self.subTest(content=content):
                if content is not None:
                    package.write_text(content, encoding='utf-8')
                item = studio_doctor.inventory()['tools']['khronos_validator']
                self.assertFalse(item['available'])
                self.assertTrue(item['hint'])
        package.write_text('{"name": "gltf-validator"}', encoding='utf-8')
        self.assertTrue(studio_doctor.inventory()['tools']['khronos_validator']['available'])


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
        self.rig['blender'] = sys.executable
        with mock.patch.object(studio_doctor.subprocess, 'run', side_effect=subprocess.TimeoutExpired('blender', 5)):
            report = studio_doctor.inventory()
        self.assertTrue(report['tools']['blender']['available'])
        self.assertEqual(report['tools']['blender']['version_check'], 'failed')
        self.assertTrue(report['core_available'])
        self.assertNotIn('/private/', json.dumps(report))

    def test_video_tools_are_optional_for_2d(self):
        for ffmpeg, ffprobe in ((None, 'ffprobe'), ('ffmpeg', None), (None, None)):
            with self.subTest(ffmpeg=ffmpeg, ffprobe=ffprobe):
                self.rig['ffmpeg'] = ffmpeg
                studio_doctor.shutil.which.side_effect = {'ffprobe': ffprobe}.get
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(studio_doctor.main(['--json']), 0)
                report = json.loads(out.getvalue())
                self.assertTrue(report['core_available'])
                for name, executable in (('ffmpeg', ffmpeg), ('ffprobe', ffprobe)):
                    item = report['tools'][name]
                    self.assertEqual(item['available'], bool(executable))
                    if executable:
                        self.assertIsNone(item['hint'])
                    else:
                        self.assertIn(name, item['hint'])

    def test_blender_probe_requires_success_and_version(self):
        self.rig['blender'] = sys.executable
        for code, output in ((0, ''), (0, 'Wrapper 1.0\n'), (1, 'Blender 4.5.3\n'),
                             (0, 'Blender 3D wrapper\n'), (0, 'Blender 4.5.3/extra\n')):
            with self.subTest(code=code, output=output):
                probe = subprocess.CompletedProcess([], code, output, '')
                with mock.patch.object(studio_doctor.subprocess, 'run', return_value=probe):
                    item = studio_doctor.inventory()['tools']['blender']
                self.assertTrue(item['available'])
                self.assertEqual(item['version_check'], 'failed')
                self.assertIsNone(item['version'])
                self.assertTrue(item['hint'])

    def test_invalid_blender_stderr_preserves_json_and_core_status(self):
        self.rig['blender'] = sys.executable
        run = subprocess.run

        def run_launcher(command, **kwargs):
            self.assertEqual(command, [sys.executable, '--version'])
            launcher = "import sys\nprint('Blender 4.5.3')\nsys.stderr.buffer.write(bytes([255]))"
            return run([sys.executable, '-c', launcher], **kwargs)

        out = io.StringIO()
        with mock.patch.object(studio_doctor.subprocess, 'run', side_effect=run_launcher):
            with contextlib.redirect_stdout(out):
                self.assertEqual(studio_doctor.main(['--json']), 0)
        report = json.loads(out.getvalue())
        self.assertTrue(report['core_available'])
        item = report['tools']['blender']
        self.assertEqual(item['version_check'], 'passed')
        self.assertEqual(item['version'], '4.5.3')

    def test_missing_core_dependency_fails_and_human_output_has_hint(self):
        self.rig['packages']['Pillow'] = None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(studio_doctor.main([]), 1)
        self.assertIn('Pillow', out.getvalue())
        self.assertIn('install', out.getvalue().lower())
        self.assertNotIn('/private/', out.getvalue())

    def test_successful_blender_probe(self):
        self.rig['blender'] = sys.executable
        with mock.patch.object(studio_doctor.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'Blender 4.5.3 LTS\n', '')):
            item = studio_doctor.inventory()['tools']['blender']
        self.assertEqual(item['version_check'], 'passed')
        self.assertEqual(item['version'], '4.5.3')


if __name__ == '__main__':
    unittest.main()
