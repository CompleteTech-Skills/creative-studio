"""Host failures during legacy owner discovery must fail closed without paths."""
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


class OwnerLookupTests(unittest.TestCase):
    def test_lookup_host_error_is_typed_and_redacted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'private-run'
            root.mkdir()
            data = {'jobs': [], 'run_id': 'test-run'}
            real_lstat = Path.lstat
            for lookup in (lambda: hatch._native_budget(root, data, recovery=True),
                           lambda: reject_legacy_budget_rollback(root, data)):
                for owner in (root, root.parent):
                    target = owner / 'director-budget-owner.json'

                    def lstat(path):
                        if path == target:
                            raise PermissionError(errno.EACCES, 'Permission denied', str(path))
                        return real_lstat(path)

                    with self.subTest(lookup=lookup, owner=owner), patch.object(Path, 'lstat', lstat):
                        try:
                            lookup()
                        except RigError as error:
                            caught = error
                            rendered_traceback = ''.join(traceback.format_exception(error))
                        else:
                            self.fail('Host lookup error must stop the run')
                        error = caught
                        self.assertTrue(error.report['code'].startswith('DIRECTOR_BUDGET_'))
                        self.assertIn('Permission denied', str(error))
                        for output in (str(error), json.dumps(error.report),
                                       rendered_traceback):
                            self.assertNotIn(str(root.parent), output)
