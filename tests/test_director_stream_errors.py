"""Opened Director JSON streams report read and close failures safely."""
import errno
import json
import os
from pathlib import Path
import tempfile
import traceback
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import director_contracts as dc
from rig_errors import RigError


class DirectorStreamErrorTests(unittest.TestCase):
    def assert_safe_error(self, operation, reason, filename, private):
        try:
            result = operation()
        except RigError as error:
            self.assertEqual(error.report['code'], 'DIRECTOR_PATH')
            rendered = str(error)
            self.assertIn(filename, rendered)
            self.assertIn(reason, rendered)
            self.assertIsNone(error.__cause__)
            self.assertIsNone(error.__context__)
            output = rendered + json.dumps(error.report) + ''.join(traceback.format_exception(error))
            for text in private:
                self.assertNotIn(text, output)
        else:
            self.fail(f'expected RigError, got bytes {result!r}')

    def test_permission_link_and_disk_errors(self):
        for number in (errno.EACCES, errno.ELOOP, errno.EIO):
            with self.subTest(errno=number):
                path = r'\\private-server\private-share\folder\input.json'
                failure = OSError(number, os.strerror(number), path)
                with patch.object(dc.os, 'open', side_effect=failure):
                    self.assert_safe_error(lambda: dc._read_json_file(path), os.strerror(number),
                                           'input.json', ['private-server', 'private-share', 'folder'])

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'input.json'
            expected = b'{"kind":"tiny"}\n'
            path.write_bytes(expected)
            real_fdopen = os.fdopen

            class WrappedStream:
                def __init__(self, stream, phase):
                    self.stream = stream
                    self.phase = phase
                    self.read_called = False
                    self.close_called = False

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    self.close_called = True
                    self.stream.close()
                    if self.phase == 'close':
                        raise OSError(errno.EIO, os.strerror(errno.EIO), 'synthetic-parent-close-marker')
                    return False

                def fileno(self):
                    return self.stream.fileno()

                def read(self, size=-1):
                    self.read_called = True
                    if self.phase == 'read':
                        raise OSError(errno.EIO, os.strerror(errno.EIO), 'synthetic-parent-read-marker')
                    return self.stream.read(size)

            for phase, marker in (('read', 'synthetic-parent-read-marker'),
                                  ('close', 'synthetic-parent-close-marker')):
                with self.subTest(phase=phase):
                    opened = []

                    def scoped_fdopen(descriptor, *args, **kwargs):
                        stream = WrappedStream(real_fdopen(descriptor, *args, **kwargs), phase)
                        opened.append(stream)
                        return stream

                    with patch.object(dc.os, 'fdopen', side_effect=scoped_fdopen):
                        self.assert_safe_error(lambda: dc._read_json_file(path), os.strerror(errno.EIO),
                                               path.name, [root, marker])
                    self.assertEqual(len(opened), 1)
                    self.assertTrue(opened[0].read_called)
                    self.assertTrue(opened[0].close_called)
                    self.assertTrue(opened[0].stream.closed)

            opened = []

            def control_fdopen(descriptor, *args, **kwargs):
                stream = WrappedStream(real_fdopen(descriptor, *args, **kwargs), 'control')
                opened.append(stream)
                return stream

            with patch.object(dc.os, 'fdopen', side_effect=control_fdopen):
                self.assertEqual(dc._read_json_file(path), expected)
            self.assertTrue(opened[0].read_called)
            self.assertTrue(opened[0].close_called)
            self.assertTrue(opened[0].stream.closed)


if __name__ == '__main__':
    unittest.main()
