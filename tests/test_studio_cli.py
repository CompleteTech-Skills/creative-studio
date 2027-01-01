"""Contract tests for the top-level Studio command dispatcher."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DISPATCHER = ROOT / 'scripts' / 'studio.py'


class StudioCliTests(unittest.TestCase):
    def run_cli(self, *args, cwd=None):
        return subprocess.run([sys.executable, str(DISPATCHER), *args], cwd=cwd,
                              capture_output=True, text=True, check=False)

    def test_help_works_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_cli('--help', cwd=directory)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage:', result.stdout.lower())
        for command in ('2d', 'production', 'rig', 'model3d', 'interop', 'doctor', 'capabilities'):
            self.assertIn(command, result.stdout)

    def test_dispatch_forwards_arguments_streams_status_and_cwd(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / 'scripts'
            scripts.mkdir()
            dispatcher = scripts / 'studio.py'
            dispatcher.write_text(DISPATCHER.read_text(encoding='utf-8'), encoding='utf-8')
            target = scripts / 'rig.py'
            target.write_text(
                'import os, sys\n'
                'print("OUT:" + repr(sys.argv[1:]))\n'
                'print("ERR", file=sys.stderr)\n'
                'print("CWD:" + os.getcwd())\n'
                'raise SystemExit(17)\n', encoding='utf-8')
            caller = root / 'caller'
            caller.mkdir()
            result = subprocess.run([sys.executable, str(dispatcher), 'rig', 'validate', '--label', 'two words'],
                                    cwd=caller, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 17)
        self.assertIn("OUT:['validate', '--label', 'two words']", result.stdout)
        self.assertIn(f'CWD:{os.path.realpath(caller)}', result.stdout)
        self.assertEqual(result.stderr.strip(), 'ERR')

    def test_forwarded_help_reaches_target_script_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / 'scripts'
            scripts.mkdir()
            dispatcher = scripts / 'studio.py'
            dispatcher.write_text(DISPATCHER.read_text(encoding='utf-8'), encoding='utf-8')
            for command, script_name, help_flag in (
                    ('rig', 'rig.py', '--help'), ('doctor', 'studio_doctor.py', '--help')):
                with self.subTest(command=command):
                    (scripts / script_name).write_text(
                        'import sys\nprint("TARGET:" + repr(sys.argv[1:]))\n', encoding='utf-8')
                    result = subprocess.run(
                        [sys.executable, str(dispatcher), command, help_flag],
                        cwd=root, capture_output=True, text=True, check=False)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), f"TARGET:{[help_flag]!r}")
                    self.assertEqual(result.stderr, '')

    def test_doctor_json_matches_authoritative_script(self):
        command = [sys.executable, str(ROOT / 'scripts' / 'studio_doctor.py'), '--json']
        expected = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        actual = self.run_cli('doctor', '--json', cwd=ROOT)
        self.assertEqual(actual.returncode, expected.returncode)
        self.assertEqual(actual.stdout, expected.stdout)
        self.assertEqual(actual.stderr, expected.stderr)

    def test_end_vision_index_assigns_filesystem_probe_to_doctor(self):
        index = (ROOT / 'references' / 'end-vision-index.md').read_text(encoding='utf-8')
        self.assertIn('probes local dependencies only.', index)
        self.assertIn('[doctor.py](../scripts/doctor.py)', index)

    def test_capabilities_lists_dependencies_and_script_availability(self):
        result = self.run_cli('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        commands = data.get('commands', data)
        for name in ('2d', 'production', 'rig', 'model3d', 'interop', 'doctor', 'cad', 'geonodes', 'bridge'):
            self.assertIn(name, commands)
        for name in ('cad', 'geonodes', 'bridge'):
            item = commands[name]
            self.assertFalse(item.get('available', item.get('script_available', True)))

    def test_unavailable_commands_fail_clearly(self):
        for command in ('cad', 'geonodes', 'bridge'):
            with self.subTest(command=command):
                result = self.run_cli(command)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('unavailable', (result.stdout + result.stderr).lower())

    def test_invalid_arguments_fail_with_usage(self):
        result = self.run_cli('not-a-command')
        self.assertEqual(result.returncode, 2)
        self.assertIn('usage:', result.stderr.lower())

    def test_discovery_does_not_import_optional_entrypoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / 'scripts'
            scripts.mkdir()
            dispatcher = scripts / 'studio.py'
            dispatcher.write_text(DISPATCHER.read_text(encoding='utf-8'), encoding='utf-8')
            for name in ('hatch.py', 'production.py', 'rig.py', 'model3d.py', 'interop.py', 'studio_doctor.py',
                         'opencad.py', 'geonodes.py', 'bridge_2d3d.py'):
                (scripts / name).write_text('raise RuntimeError("entry point imported")\n', encoding='utf-8')
            result = subprocess.run([sys.executable, str(dispatcher), 'capabilities'], cwd=root,
                                    capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['schema_version'], 1)


if __name__ == '__main__':
    unittest.main()
