"""SQLite URI and failure behavior independent of the host OS."""
import os
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, read_source_bytes, sqlite_file_uri
from rig_errors import RigError


class AssetLibraryUriTests(unittest.TestCase):
    def test_library_tests_accept_a_symlinked_temp_directory(self):
        temporary_directory = tempfile.TemporaryDirectory
        with tempfile.TemporaryDirectory() as outer:
            outer = Path(outer).resolve()
            link = outer / 'temp-link'
            try:
                link.symlink_to(outer, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'directory symlinks unavailable: {exc}')

            @contextmanager
            def linked_temp_directory():
                with temporary_directory(dir=outer) as actual:
                    yield str(link / Path(actual).name)

            with patch(__name__ + '.tempfile', SimpleNamespace(TemporaryDirectory=linked_temp_directory)):
                for name in ('test_reopened_library_keeps_reader_descriptor_cleanup',
                             'test_special_characters_open_and_reopen_locally',
                             'test_open_failure_is_typed_redacted_and_creation_is_removed'):
                    with self.subTest(test=name):
                        getattr(self, name)()

    def test_guide_preserves_share_and_search_prerequisites(self):
        guide = (Path(__file__).resolve().parents[1] /
                 'references' / 'asset-library-foundation.md').read_text(encoding='utf-8')
        self.assertIn('empty-authority SQLite URI', guide)
        self.assertIn('asset search command proposed in #1216 is not available', guide)

    def test_reopened_library_keeps_reader_descriptor_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library # percent%'
            AssetLibrary(root, create=True)
            AssetLibrary(root)
            source = Path(tmp).resolve() / 'source'
            source.write_bytes(b'payload')
            descriptors = []

            def refuse_stream(fd, *args, **kwargs):
                descriptors.append(fd)
                raise OSError('stream refused')

            with patch('asset_library.os.fdopen', side_effect=refuse_stream):
                with self.assertRaises(RigError):
                    read_source_bytes(source)
            self.assertEqual(len(descriptors), 1)
            with self.assertRaises(OSError):
                os.fstat(descriptors[0])

    def test_windows_paths_are_encoded_without_a_uri_host(self):
        cases = [
            (PureWindowsPath(r'\\server\share\space #?%\library.sqlite3'),
             'file:////server/share/space%20%23%3F%25/library.sqlite3'),
            (PureWindowsPath(r'C:\space #?%\library.sqlite3'),
             'file:///C:/space%20%23%3F%25/library.sqlite3'),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                self.assertEqual(sqlite_file_uri(path), expected)
        for path in (PureWindowsPath(r'\\?\C:\library.sqlite3'),
                     PureWindowsPath(r'\\?\UNC\server\share\library.sqlite3')):
            with self.subTest(path=path), self.assertRaises(RigError):
                sqlite_file_uri(path)

    def test_special_characters_open_and_reopen_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'space # percent%'
            if __import__('os').name != 'nt':
                root = root.with_name(root.name + '?')
            AssetLibrary(root, create=True)
            AssetLibrary(root)

    def test_open_failure_is_typed_redacted_and_creation_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            with patch('asset_library.sqlite3.connect', side_effect=sqlite3.OperationalError('server share')):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_DATABASE')
            self.assertNotIn('server', str(failure.exception))
            self.assertNotIn('share', str(failure.exception.report))
            self.assertFalse(root.exists())
            AssetLibrary(root, create=True)
            with patch('asset_library.sqlite3.connect', side_effect=sqlite3.OperationalError('server share')):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root)
            self.assertNotIn('server', str(failure.exception.report))
            self.assertTrue(root.exists())

    def test_later_connection_failure_also_cleans_new_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            connect = sqlite3.connect
            calls = 0

            def fail_second(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise sqlite3.OperationalError('server share')
                return connect(*args, **kwargs)

            with patch('asset_library.sqlite3.connect', side_effect=fail_second):
                with self.assertRaises(RigError):
                    AssetLibrary(root, create=True)
            self.assertFalse(root.exists())

    def test_third_connection_failure_never_exposes_ready_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            connect = sqlite3.connect
            calls = 0

            def fail_third(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    with self.assertRaises(RigError) as opener:
                        AssetLibrary(root)
                    self.assertEqual(opener.exception.report['code'], 'LIBRARY_ROOT')
                    raise sqlite3.OperationalError('private share')
                return connect(*args, **kwargs)

            with patch('asset_library.sqlite3.connect', side_effect=fail_third):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(calls, 3)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_DATABASE')
            self.assertEqual(list(root.parent.iterdir()), [])

    def test_racing_creator_keeps_committed_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            initialize = AssetLibrary._initialize
            events = []

            def race(library, create):
                initialize(library, create)
                with patch.object(AssetLibrary, '_initialize', initialize):
                    winner = AssetLibrary(root, create=True)
                    events.append(winner.append_event('race', expected_revision=0, document={'ok': True}))

            with patch.object(AssetLibrary, '_initialize', race):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_ROOT')
            self.assertEqual(len(events), 1)
            self.assertEqual(AssetLibrary(root).events('race'), events)
            self.assertEqual(list(root.parent.iterdir()), [root])

    def test_cleanup_failure_preserves_redacted_database_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            with patch('asset_library.sqlite3.connect', side_effect=sqlite3.OperationalError('private share')), \
                 patch('asset_library.shutil.rmtree', side_effect=PermissionError('private cleanup')) as cleanup:
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            cleanup.assert_called_once()
            stage = cleanup.call_args.args[0]
            self.assertEqual(stage.parent, root.parent)
            self.assertNotEqual(stage, root)
            self.assertFalse(root.exists())
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_DATABASE')
            self.assertNotIn('private', str(failure.exception.report))

    def test_schema_failure_removes_new_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            with patch('asset_library.INDEX_SCHEMA', 'invalid SQL'):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_STORAGE')
            self.assertFalse(root.exists())

    def test_device_path_keeps_path_error_before_creation(self):
        with patch.object(Path, 'absolute') as absolute:
            absolute.return_value = PureWindowsPath(r'\\.\C:\library')
            with self.assertRaises(RigError) as failure:
                AssetLibrary('library', create=True)
        self.assertEqual(failure.exception.report['code'], 'LIBRARY_PATH')
