"""User-supplied rig JSON is admitted without following links or blocking."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_test_helpers import fixture


class RigCliJsonInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name).resolve()
        cls.rig = fixture(cls.root)
        cls.valid = cls.root / 'valid.json'
        cls.valid.write_text('{}')
        cls.directory = cls.root / 'directory'
        cls.directory.mkdir()
        cls.large = cls.root / 'large.json'
        with cls.large.open('wb') as stream:
            stream.truncate(32 * 1024 * 1024 + 1)
        cls.link = cls.root / 'link.json'
        try:
            cls.link.symlink_to(cls.valid)
        except (OSError, NotImplementedError):
            cls.link = None
        cls.pipe = cls.root / 'pipe'
        if hasattr(os, 'mkfifo'):
            os.mkfifo(cls.pipe)
        else:
            cls.pipe = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def snapshot(self):
        return {str(p.relative_to(self.rig.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.rig.root.rglob('*') if p.is_file()}

    def test_rejects_unsafe_json_for_every_flag_without_changing_run(self):
        cases = [
            ('configure', '--file', []),
            ('bone-edit', '--file', ['--bone', 'b1', '--author', 'test', '--reason', 'test']),
            ('animate', '--file', []),
            ('pose', '--file', []),
            ('correct', '--receipt', []),
            ('review-apply', '--receipt', []),
            ('auto', '--landmarks', []),
            ('weights', '--regions', []),
            ('pose', '--pose', []),
            ('retarget', '--profile', ['--source', 'unused', '--clip', 'bend']),
            ('state-map', '--recipes', []),
        ]
        inputs = [self.directory, self.large, self.link, self.pipe]
        before = self.snapshot()
        for command, flag, extra in cases:
            for path in inputs:
                if path is None:
                    continue  # Platform does not support creating this fixture.
                with self.subTest(command=command, flag=flag, path=path.name):
                    try:
                        result = subprocess.run([sys.executable, str(ROOT / 'scripts/rig.py'), command,
                            '--run-dir', str(self.rig.root), flag, str(path), *extra],
                            capture_output=True, text=True, timeout=5)
                    except subprocess.TimeoutExpired:
                        self.fail('CLI blocked on an unsafe input')
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    report = json.loads(result.stdout)
                    self.assertFalse(report['ok'])
                    self.assertNotIn(str(self.root), result.stdout + result.stderr)
                    self.assertEqual(before, self.snapshot())

    def test_missing_file_error_and_exception_chain_hide_path(self):
        import rig
        from rig_errors import RigError
        missing = self.root / 'missing.json'
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/rig.py'), 'configure',
            '--run-dir', str(self.rig.root), '--file', str(missing)], capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(str(self.root), result.stdout + result.stderr)
        with self.assertRaises(RigError) as caught:
            rig.read_input_json(missing)
        self.assertIsNone(caught.exception.__cause__)
        self.assertIsNone(caught.exception.__context__)
        self.assertNotIn(str(self.root), str(caught.exception.report))

    def test_pose_name_still_selects_clip(self):
        import rig
        with mock.patch('rig_models.load_rig', return_value=object()), \
             mock.patch('rig_operations.pose_operation', return_value={}) as operation:
            rig.dispatch(rig.parser().parse_args(['pose', '--run-dir', 'unused', '--pose', 'bend']))
        self.assertEqual(operation.call_args.args[1]['clip'], 'bend')

    def test_reader_accepts_regular_json_and_hides_unsafe_source_chain(self):
        import rig
        from rig_errors import RigError
        self.valid.write_text('{"answer":42}')
        self.assertEqual(rig.read_input_json(self.valid), {'answer': 42})
        for path in (self.directory, self.large, self.link, self.pipe):
            if path is None:
                continue
            with self.subTest(path=path.name), self.assertRaises(RigError) as caught:
                rig.read_input_json(path)
            self.assertIsNone(caught.exception.__context__)
            self.assertIsNone(caught.exception.__cause__)
            self.assertNotIn(str(self.root), str(caught.exception.report))
        self.valid.write_text('{}')

    def test_strict_json_decoding_remains_in_force(self):
        import rig
        from rig_errors import RigError
        for payload in ('{"x":NaN}', '{"x":1,"x":2}', '[' * 66 + '0' + ']' * 66):
            self.valid.write_text(payload)
            with self.subTest(payload=payload[:15]), self.assertRaises(RigError):
                rig.read_input_json(self.valid)
        self.valid.write_text('{}')
