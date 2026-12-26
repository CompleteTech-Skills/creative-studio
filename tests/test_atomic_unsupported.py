"""Exclusive rename diagnostics without requiring a special filesystem."""
import ctypes
import errno
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import atomic_publish as atomic


class FailedOperation:
    def __init__(self, error):
        self.error = error

    def __call__(self, *args):
        ctypes.set_errno(self.error)
        return -1


class UnsupportedRenameTests(unittest.TestCase):
    def test_unsupported_operations_preserve_source_for_paths_and_descriptors(self):
        if not sys.platform.startswith('linux'):
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.write_bytes(b'payload')
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for error in (errno.EINVAL, errno.EOPNOTSUPP):
                    for relative in (False, True):
                        with self.subTest(error=error, relative=relative):
                            library = mock.Mock(renameat2=FailedOperation(error))
                            with mock.patch.object(atomic.ctypes, 'CDLL', return_value=library):
                                with self.assertRaises(OSError) as caught:
                                    if relative:
                                        atomic._rename_no_replace('source', 'destination', source_dir_fd=fd, destination_dir_fd=fd)
                                    else:
                                        atomic._rename_no_replace(source, root / 'destination')
                            self.assertEqual(caught.exception.errno, errno.ENOTSUP)
                            self.assertIn('drive', str(caught.exception).lower())
                            self.assertEqual(source.read_bytes(), b'payload')
                            self.assertFalse((root / 'destination').exists())
            finally:
                os.close(fd)

    @unittest.skipIf(os.name == 'nt', 'descriptor calls require POSIX')
    def test_darwin_enotsup_reports_drive_for_both_rename_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.write_bytes(b'payload')
            fd = os.open(root, os.O_RDONLY)
            try:
                for relative in (False, True):
                    with self.subTest(relative=relative):
                        operation = FailedOperation(45)
                        library = mock.Mock(renamex_np=operation, renameatx_np=operation)
                        with mock.patch.object(atomic.sys, 'platform', 'darwin'), \
                             mock.patch.object(atomic.errno, 'ENOTSUP', 45), \
                             mock.patch.object(atomic.errno, 'EOPNOTSUPP', 102), \
                             mock.patch.object(atomic.ctypes, 'CDLL', return_value=library):
                            with self.assertRaises(OSError) as caught:
                                if relative:
                                    atomic._rename_no_replace('source', 'destination', source_dir_fd=fd, destination_dir_fd=fd)
                                else:
                                    atomic._rename_no_replace(source, root / 'destination')
                        self.assertEqual(caught.exception.errno, 45)
                        self.assertIn('drive', str(caught.exception).lower())
                        self.assertEqual(source.read_bytes(), b'payload')
                        self.assertFalse((root / 'destination').exists())
            finally:
                os.close(fd)

    @unittest.skipIf(os.name == 'nt', 'POSIX rename operations only')
    def test_missing_system_operation_does_not_recommend_another_drive(self):
        from types import SimpleNamespace
        for platform, library in (
                ('linux', SimpleNamespace()),
                ('darwin', SimpleNamespace()),
                ('linux', SimpleNamespace(renameat2=FailedOperation(errno.ENOSYS)))):
            with self.subTest(platform=platform, library=library):
                with mock.patch.object(atomic.sys, 'platform', platform), \
                     mock.patch.object(atomic.ctypes, 'CDLL', return_value=library):
                    with self.assertRaises(OSError) as caught:
                        atomic._rename_no_replace('source', 'destination')
                self.assertEqual(caught.exception.errno, errno.ENOTSUP)
                self.assertIn('unavailable', str(caught.exception))
                self.assertNotIn('drive', str(caught.exception).lower())

    def test_existing_and_nested_destinations_and_other_errors(self):
        if not sys.platform.startswith('linux'):
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source'; source.mkdir()
            nested = source / 'nested'; nested.mkdir()
            existing = root / 'existing'; existing.mkdir()
            with self.assertRaises(FileExistsError):
                atomic._rename_no_replace(source, existing)
            with self.assertRaises(OSError) as caught:
                atomic._rename_no_replace(source, nested / 'target')
            self.assertEqual(caught.exception.errno, errno.EINVAL)
            parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            child = os.open(nested, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(OSError) as caught:
                    atomic._rename_no_replace('source', 'target', source_dir_fd=parent, destination_dir_fd=child)
                self.assertEqual(caught.exception.errno, errno.EINVAL)
            finally:
                os.close(parent); os.close(child)
            with mock.patch.object(atomic.ctypes, 'CDLL', return_value=mock.Mock(renameat2=FailedOperation(errno.ENOSPC))):
                with self.assertRaises(OSError) as caught:
                    atomic._rename_no_replace(source, root / 'new')
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
