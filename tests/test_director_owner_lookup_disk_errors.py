"""Disk errors during ancestor owner discovery fail closed without paths."""
import errno
import json
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch

import hatch
from director_budget import reject_legacy_budget_rollback
from rig_errors import RigError


class OwnerLookupDiskErrorTests(unittest.TestCase):
    def test_ancestor_disk_error_is_typed_and_redacted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'private-run'
            root.mkdir()
            data = {'jobs': [], 'run_id': 'test-run'}
            ancestor_owner = root.parent / 'director-budget-owner.json'
            real_lstat = Path.lstat

            def lstat(path):
                if path == ancestor_owner:
                    raise OSError(errno.EIO, 'Input/output error', str(path))
                return real_lstat(path)

            lookups = (
                lambda: hatch._native_budget(root, data, recovery=True),
                lambda: reject_legacy_budget_rollback(root, data),
            )
            with patch.object(Path, 'lstat', lstat):
                for lookup in lookups:
                    with self.subTest(lookup=lookup):
                        try:
                            lookup()
                        except RigError as error:
                            caught = error
                            rendered_traceback = ''.join(traceback.format_exception(error))
                        else:
                            self.fail('Disk lookup error must stop the run')
                        error = caught
                        self.assertEqual(error.report['code'], 'DIRECTOR_BUDGET_PATH')
                        self.assertIn('Input/output error', str(error))
                        self.assertIsNone(error.__cause__)
                        self.assertIsInstance(error.__context__, OSError)
                        for output in (str(error), json.dumps(error.report), rendered_traceback):
                            self.assertNotIn(root.parent.name, output)

    def test_absent_ancestor_owner_is_not_a_disk_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'private-run'
            root.mkdir()
            data = {'jobs': [], 'run_id': 'test-run'}

            self.assertIsNone(hatch._native_budget(root, data, recovery=True))
            self.assertIsNone(reject_legacy_budget_rollback(root, data))


class OwnerLookupLeakDetectionTests(unittest.TestCase):
    def assert_detects_leak(self, kind):
        def lookup(root, *args, **kwargs):
            asset = 'C:\\private\\' + root.parent.name + '\\owner.json' if kind == 'report' else None
            error = RigError('DIRECTOR_BUDGET_PATH', 'Input/output error', asset=asset)
            try:
                raise OSError(errno.EIO, 'Input/output error')
            except OSError:
                if kind == 'traceback':
                    code = compile('raise error from None', root.parent.name + '/private.py', 'exec')
                    exec(code, {'error': error})
                raise error from None

        case = OwnerLookupDiskErrorTests('test_ancestor_disk_error_is_typed_and_redacted')
        result = unittest.TestResult()
        with patch.object(hatch, '_native_budget', lookup), \
                patch(__name__ + '.reject_legacy_budget_rollback', lookup):
            case.run(result)
        self.assertEqual(len(result.failures), 2, result.errors)
        self.assertFalse(result.errors)

    def test_private_traceback_frame_is_detected(self):
        self.assert_detects_leak('traceback')

    def test_json_escaped_report_path_is_detected(self):
        self.assert_detects_leak('report')
