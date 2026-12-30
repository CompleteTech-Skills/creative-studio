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
    def test_ancestry_close_failure_preserves_reused_fd_and_einval(self):
        if os.name == 'nt':
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            parent = os.open(root, os.O_RDONLY)
            upper = os.open(root.parent, os.O_RDONLY)
            live = {parent, upper}
            real_open, real_close = os.open, os.close

            def close(fd):
                real_close(fd)
                live.remove(fd)
                if len(closes.call_args_list) == 1:
                    # Simulate another opener taking the number before close reports EIO.
                    reused = real_open(os.devnull, os.O_RDONLY)
                    live.add(reused)
                    self.assertEqual(reused, parent)
                    raise OSError(errno.EIO, 'close failed')

            operation = FailedOperation(errno.EINVAL)
            library = mock.Mock(renameat2=operation, renamex_np=operation)
            try:
                with (mock.patch.object(ctypes, 'CDLL', return_value=library),
                      mock.patch.object(os, 'O_PATH', os.O_RDONLY, create=True),
                      mock.patch.object(os, 'open', side_effect=[parent, upper]),
                      mock.patch.object(os, 'close', side_effect=close) as closes,
                      self.assertRaises(OSError) as caught):
                    atomic._rename_no_replace(source, root / 'target')
                self.assertEqual(caught.exception.errno, errno.EINVAL)
                self.assertEqual(closes.call_args_list, [mock.call(parent), mock.call(upper)])
                os.fstat(parent)
            finally:
                for fd in live:
                    real_close(fd)

    def test_interrupted_ancestry_stat_closes_both_descriptors(self):
        if os.name == 'nt':
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            with (mock.patch.object(os, 'O_PATH', os.O_RDONLY, create=True),
                  mock.patch.object(os, 'open', side_effect=[31, 32]),
                  mock.patch.object(os, 'fstat', side_effect=[root.stat(), KeyboardInterrupt]),
                  mock.patch.object(os, 'close') as close,
                  self.assertRaises(KeyboardInterrupt)):
                atomic._destination_inside_source(source, root / 'target', None, None)
            self.assertCountEqual(close.call_args_list, [mock.call(31), mock.call(32)])

    def test_directory_target_with_trailing_slashes_checks_its_parent(self):
        if os.name == 'nt':
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            library = mock.Mock(renameat2=FailedOperation(errno.EINVAL))
            with (mock.patch.object(atomic.sys, 'platform', 'linux'),
                  mock.patch.object(ctypes, 'CDLL', return_value=library)):
                for parent, expected in ((root, errno.ENOTSUP), (source, errno.EINVAL)):
                    for convert in (str, os.fsencode):
                        target = convert(str(parent / 'target') + '//')
                        with self.subTest(target=target):
                            with self.assertRaises(OSError) as caught:
                                atomic._rename_no_replace(source, target)
                            self.assertEqual(caught.exception.errno, expected)
                            self.assertEqual(caught.exception.filename, str(target))
                            self.assertFalse((parent / 'target').exists())

    def test_unsupported_rename_reports_the_validated_destination(self):
        destination = mock.MagicMock(spec=os.PathLike)
        destination.__fspath__.side_effect = ['target', 'different']
        library = mock.Mock(renameat2=FailedOperation(errno.EOPNOTSUPP))
        with (mock.patch.object(atomic.os, 'name', 'posix'),
              mock.patch.object(atomic.sys, 'platform', 'linux'),
              mock.patch.object(atomic.ctypes, 'CDLL', return_value=library)):
            with self.assertRaises(OSError) as caught:
                atomic._rename_no_replace('source', destination)
        destination.__fspath__.assert_called_once_with()
        self.assertEqual(caught.exception.filename, 'target')
        self.assertIn('another drive', caught.exception.strerror)

    def test_unsupported_operations_preserve_source_for_paths_and_descriptors(self):
        if not sys.platform.startswith('linux'):
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.write_bytes(b'payload')
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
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
                            message = caught.exception.strerror
                            self.assertIn("This drive can't publish without the risk of replacing something", message)
                            self.assertIn('choose a folder on another drive', message)
                            if error == errno.EINVAL:
                                self.assertIn('if your system supports', message)
                            elif error == errno.ENOSYS:
                                self.assertIn('unavailable on this system', message)
                            else:
                                self.assertNotIn('system', message)
                            self.assertEqual(source.read_bytes(), b'payload')
                            self.assertFalse((root / 'destination').exists())
            finally:
                os.close(fd)

    def test_darwin_enotsup_reports_drive_for_both_rename_operations(self):
        if os.name == 'nt':
            return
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

    def test_missing_system_operation_does_not_recommend_another_drive(self):
        if os.name == 'nt':
            return
        from types import SimpleNamespace
        for platform in ('linux', 'darwin'):
            with self.subTest(platform=platform):
                with mock.patch.object(atomic.sys, 'platform', platform), \
                     mock.patch.object(atomic.ctypes, 'CDLL', return_value=SimpleNamespace()):
                    with self.assertRaises(OSError) as caught:
                        atomic._rename_no_replace('source', 'destination')
                self.assertEqual(caught.exception.errno, errno.ENOTSUP)
                self.assertIn('exclusive rename is unavailable', caught.exception.strerror)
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

    def test_windows_path_and_handle_rename_errors(self):
        import atomic_windows as windows
        for code in (50, 120, 5, 87, 80, 183):
            for by_handle in (False, True):
                with self.subTest(code=code, by_handle=by_handle):
                    native = OSError(errno.EINVAL, 'native error')
                    native.winerror = code
                    with mock.patch.object(atomic.os, 'name', 'nt'), \
                         mock.patch.object(atomic.os, 'rename', side_effect=native), \
                         mock.patch.object(windows, '_api') as api, \
                         mock.patch.object(ctypes, 'get_last_error', create=True, return_value=code), \
                         mock.patch.object(ctypes, 'WinError', create=True, return_value=native):
                        api.return_value.SetFileInformationByHandle.return_value = False
                        with self.assertRaises(OSError) as caught:
                            if by_handle:
                                windows._rename_handle(1, 'destination')
                            else:
                                atomic._rename_no_replace('source', 'destination')
                    if code in (50, 120):
                        self.assertEqual(caught.exception.errno, errno.ENOTSUP)
                        self.assertEqual(caught.exception.filename, 'destination')
                        if code == 50:
                            self.assertIn('another drive', caught.exception.strerror)
                        else:
                            self.assertIn('unavailable on this system', caught.exception.strerror)
                            self.assertNotIn('drive', caught.exception.strerror)
                    elif by_handle and code in (80, 183):
                        self.assertIsInstance(caught.exception, FileExistsError)
                    else:
                        self.assertIs(caught.exception, native)

    def test_search_only_ancestor_for_sibling_and_nested_directories(self):
        if os.name == 'nt':
            return
        with tempfile.TemporaryDirectory() as tmp:
            ancestor = Path(tmp)
            parent = ancestor / 'parent'
            source = parent / 'source'
            nested = source / 'nested'
            nested.mkdir(parents=True)
            parent_fd = os.open(parent, os.O_RDONLY)
            nested_fd = os.open(nested, os.O_RDONLY)
            operation = FailedOperation(errno.EINVAL)
            library = mock.Mock(renameat2=operation, renamex_np=operation, renameatx_np=operation)
            try:
                ancestor.chmod(0o100)
                for relative in (False, True):
                    for directory, fd, expected in ((parent, parent_fd, errno.ENOTSUP),
                                                    (nested, nested_fd, errno.EINVAL)):
                        with self.subTest(relative=relative, directory=directory), \
                             mock.patch.object(ctypes, 'CDLL', return_value=library):
                            with self.assertRaises(OSError) as caught:
                                if relative:
                                    atomic.rename_no_replace_at(parent_fd, 'source', fd, 'target')
                                else:
                                    atomic._rename_no_replace(source, directory / 'target')
                            self.assertEqual(caught.exception.errno, expected)
                            self.assertEqual('another drive' in str(caught.exception), expected == errno.ENOTSUP)
            finally:
                ancestor.chmod(0o700)
                os.close(nested_fd)
                os.close(parent_fd)

    def test_stat_only_ancestry_follows_aliases_without_search_flags(self):
        if os.name == 'nt':
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            child = source / 'child'
            child.mkdir(parents=True)
            alias = root / 'alias'
            alias.symlink_to(child, target_is_directory=True)
            fd = os.open(alias, os.O_RDONLY)
            try:
                with mock.patch.object(os, 'O_PATH', None, create=True), \
                     mock.patch.object(os, 'O_SEARCH', None, create=True), \
                     mock.patch.object(os, 'open', side_effect=PermissionError):
                    self.assertTrue(atomic._destination_inside_source(source, alias / 'target', None, None))
                    self.assertTrue(atomic._destination_inside_source(source, 'target', None, fd))
                    self.assertFalse(atomic._destination_inside_source(source, root / 'target', None, None))
            finally:
                os.close(fd)
