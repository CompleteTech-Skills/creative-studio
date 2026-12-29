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
                        with self.assertRaises(RigError) as caught:
                            lookup()
                        error = caught.exception
                        rendered_traceback = ''.join(traceback.format_exception(error))
                        self.assertEqual(error.report['code'], 'DIRECTOR_BUDGET_PATH')
                        self.assertIn('Input/output error', str(error))
                        self.assertIsNone(error.__cause__)
                        self.assertIsInstance(error.__context__, OSError)
                        for output in (str(error), json.dumps(error.report), rendered_traceback):
                            self.assertNotIn(str(directory), output)

    def test_absent_ancestor_owner_is_not_a_disk_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'private-run'
            root.mkdir()
            data = {'jobs': [], 'run_id': 'test-run'}

            self.assertIsNone(hatch._native_budget(root, data, recovery=True))
            self.assertIsNone(reject_legacy_budget_rollback(root, data))
