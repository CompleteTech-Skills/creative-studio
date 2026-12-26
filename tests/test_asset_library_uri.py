"""SQLite URI and failure behavior independent of the host OS."""
import os
from pathlib import Path, PureWindowsPath
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary, read_source_bytes, sqlite_file_uri
from rig_errors import RigError


class AssetLibraryUriTests(unittest.TestCase):
    def test_guide_preserves_share_and_search_prerequisites(self):
        guide = (Path(__file__).resolve().parents[1] /
                 'references' / 'asset-library-foundation.md').read_text(encoding='utf-8')
        self.assertIn('empty-authority SQLite URI', guide)
        self.assertIn('asset search command proposed in #1216 is not available', guide)

    def test_reopened_library_keeps_reader_descriptor_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'library # percent%'
            AssetLibrary(root, create=True)
            AssetLibrary(root)
            source = Path(tmp) / 'source'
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
            root = Path(tmp) / 'space # percent%'
            if __import__('os').name != 'nt':
                root = root.with_name(root.name + '?')
            AssetLibrary(root, create=True)
            AssetLibrary(root)

    def test_open_failure_is_typed_redacted_and_creation_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'library'
            with patch('asset_library.sqlite3.connect', side_effect=sqlite3.OperationalError('server share')):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_STORAGE')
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
            root = Path(tmp) / 'library'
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
