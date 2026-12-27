"""Document read diagnostics retain reasons without exposing local folders."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch

import director_contracts as dc
from rig_errors import RigError


class DirectorReadErrorTests(unittest.TestCase):
    def assert_safe_error(self, read, reason, filename, private):
        try:
            read()
        except RigError as error:
            self.assertEqual(error.report['code'], 'DIRECTOR_PATH')
            self.assertIn(reason, str(error))
            self.assertIn(filename, str(error))
            self.assertIsNone(error.__cause__)
            self.assertIsNone(error.__context__)
            output = str(error) + json.dumps(error.report) + ''.join(traceback.format_exception(error))
            for text in private:
                self.assertNotIn(text, output)
        else:
            self.fail('expected RigError')

    def test_missing_file_and_cli_report(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'private-folder' / 'missing.json'
            self.assert_safe_error(lambda: dc.load_document(path), os.strerror(errno.ENOENT),
                                   'missing.json', [root, 'private-folder'])
            script = Path(dc.__file__)
            result = subprocess.run([sys.executable, str(script), '--bundle', str(path)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(os.strerror(errno.ENOENT), result.stdout + result.stderr)
            self.assertNotIn(root, result.stdout + result.stderr)

    def test_permission_link_and_disk_errors(self):
        # Inject OS failures so these cases run even under elevated privileges and
        # on Windows hosts where creating symlinks may require special access.
        for number in (errno.EACCES, errno.ELOOP, errno.EIO):
            with self.subTest(errno=number):
                path = r'\\private-server\private-share\folder\input.json'
                failure = OSError(number, os.strerror(number), path)
                with patch.object(dc.os, 'open', side_effect=failure):
                    self.assert_safe_error(lambda: dc._read_json_file(path), os.strerror(number),
                                           'input.json', ['private-server', 'private-share', 'folder'])

    def test_invalid_path(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'private-folder', 'bad\0name.json')
            self.assert_safe_error(lambda: dc._read_json_file(path), 'embedded null',
                                   'bad', [root, 'private-folder'])

    def test_posix_filename_with_backslash(self):
        if os.name == 'nt':
            return  # Backslash is a path separator on Windows.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'private-folder' / r'chapter\draft.json'
            self.assert_safe_error(lambda: dc._read_json_file(path), os.strerror(errno.ENOENT),
                                   repr(path.name), [root, 'private-folder'])

    def test_posix_filename_case_does_not_skip_on_windows(self):
        case = DirectorReadErrorTests('test_posix_filename_with_backslash')
        result = unittest.TestResult()
        with patch.object(os, 'name', 'nt'):
            case.run(result)
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.skipped, [])
        self.assertTrue(result.wasSuccessful(), (result.errors, result.failures))

    def test_unc_share_without_filename(self):
        for path in (r'\\private-server\private-share', '//private-server/private-share'):
            with self.subTest(path=path):
                with patch.object(dc.os, 'open', side_effect=OSError(errno.ENOENT, 'missing')):
                    self.assert_safe_error(lambda: dc._read_json_file(path), os.strerror(errno.ENOENT),
                                           '<unnamed>', ['private-server', 'private-share'])


if __name__ == '__main__':
    unittest.main()
