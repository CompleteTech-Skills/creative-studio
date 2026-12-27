"""SQLite URI and failure behavior independent of the host OS."""
import os
from contextlib import closing, contextmanager
from pathlib import Path, PureWindowsPath
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from asset_library import INDEX_SCHEMA, AssetLibrary, read_source_bytes, sqlite_file_uri
from rig_errors import RigError


class AssetLibraryUriTests(unittest.TestCase):
    # Public delivery treats unexpected skips as failures, and Windows accounts
    # may not create symlinks, so define this test only on POSIX.
    if os.name == 'posix':
        def test_library_tests_accept_a_symlinked_temp_directory(self):
            temporary_directory = tempfile.TemporaryDirectory
            with tempfile.TemporaryDirectory() as outer:
                outer = Path(outer).resolve()
                link = outer / 'temp-link'
                link.symlink_to(outer, target_is_directory=True)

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

    def test_database_operation_and_close_failures_are_redacted(self):
        connect = sqlite3.connect

        class RefuseOperation(sqlite3.Connection):
            def execute(self, *args, **kwargs):
                raise sqlite3.InterfaceError('private share')

        class RefuseClose(sqlite3.Connection):
            def close(self):
                super().close()
                raise sqlite3.OperationalError('private share')

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            for factory in (RefuseOperation, RefuseClose):
                with self.subTest(factory=factory.__name__), patch(
                        'asset_library.sqlite3.connect',
                        side_effect=lambda *a, **kw: connect(*a, factory=factory, **kw)):
                    with self.assertRaises(RigError) as failure:
                        AssetLibrary(parent / 'library', create=True)
                    self.assertEqual(failure.exception.report['code'], 'LIBRARY_STORAGE')
                    self.assertNotIn('private', str(failure.exception.report))
                    self.assertTrue(failure.exception.__suppress_context__)
                    self.assertEqual(list(parent.iterdir()), [])

    def test_device_path_keeps_path_error_before_creation(self):
        with patch.object(Path, 'absolute') as absolute:
            absolute.return_value = PureWindowsPath(r'\\.\C:\library')
            with self.assertRaises(RigError) as failure:
                AssetLibrary('library', create=True)
        self.assertEqual(failure.exception.report['code'], 'LIBRARY_PATH')

    if os.name == 'posix':
        def test_short_library_at_sqlite_path_limit(self):
            with tempfile.TemporaryDirectory() as tmp:
                parent = Path(tmp).resolve()
                # A one-byte name gives SQLite a 497-byte database path.
                # A 17-byte stage would exceed the Unix VFS limit of 512.
                while (remaining := 479 - len(os.fsencode(parent))) > 0:
                    # Split large gaps without leaving a lone separator.
                    step = remaining if remaining <= 128 else 64
                    parent /= 'd' * (step - 1)
                    parent.mkdir()

                root = parent / 'x'
                root.mkdir()
                database = root / 'library.sqlite3'
                connection = sqlite3.connect(database)
                try:
                    connection.execute('CREATE TABLE probe(value)')
                finally:
                    connection.close()
                database.unlink()
                root.rmdir()

                AssetLibrary(root, create=True)
                AssetLibrary(root)
                self.assertEqual(list(parent.iterdir()), [root])

    def test_short_stage_skips_destination_and_occupied_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / 'X'
            occupied = parent / 'b'
            occupied.mkdir()
            marker = occupied / 'keep'
            marker.write_bytes(b'original')

            initialize = AssetLibrary._initialize

            def check_stage(library, create):
                self.assertEqual(library.root, parent / 'c')
                self.assertFalse(root.exists())
                initialize(library, create)

            with patch('random.SystemRandom.sample', return_value=['x', 'b', 'c']), \
                 patch.object(AssetLibrary, '_initialize', check_stage):
                AssetLibrary(root, create=True)
            self.assertEqual(marker.read_bytes(), b'original')
            self.assertEqual(set(parent.iterdir()), {occupied, root})
            AssetLibrary(root)

    def test_long_library_name_reopens_or_leaves_no_library(self):
        def encoded_length(name):
            return len(name.encode('utf-16-le')) // 2 if os.name == 'nt' else len(os.fsencode(name))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            parent = base
            target_parent = 120 if os.name == 'nt' else 320
            while encoded_length(str(parent)) < target_parent:
                parent = parent / ('d' * 40)
                parent.mkdir()

            cases = (
                (parent, 'a' * 60),
                (parent, 'a' * 130),
                (parent, 'é' * 100),
            ) if os.name == 'nt' else (
                (parent, 'a' * 100),
                (parent, 'a' * 200),
                (parent, 'é' * 100),
                (base, 'a' * 255),
            )
            for directory, name in cases:
                with self.subTest(parent_len=encoded_length(str(directory)),
                                  name_len=len(name), encoded=encoded_length(name)):
                    root = directory / name
                    before = set(directory.iterdir())
                    try:
                        AssetLibrary(root, create=True)
                    except RigError as exc:
                        self.assertIn(exc.report['code'],
                                      ('LIBRARY_ROOT', 'LIBRARY_DATABASE', 'LIBRARY_DURABILITY', 'LIBRARY_STORAGE'))
                        self.assertFalse(root.exists())
                        self.assertEqual(set(directory.iterdir()), before)
                    else:
                        AssetLibrary(root)
                        self.assertEqual(set(directory.iterdir()), before | {root})
                        shutil.rmtree(root)

    def test_stage_name_matches_destination_encoded_length(self):
        def encoded_length(name):
            return len(name.encode('utf-16-le')) // 2 if os.name == 'nt' else len(os.fsencode(name))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            for name in ('x', 'é', 'ab', 'a' * 16, 'a' * 80, 'é' * 40):
                with self.subTest(name_len=len(name), encoded=encoded_length(name)):
                    root = base / name
                    stages = []
                    initialize = AssetLibrary._initialize

                    def record_stage(library, create):
                        if create:
                            stages.append(library.root)
                        return initialize(library, create)

                    with patch.object(AssetLibrary, '_initialize', record_stage):
                        AssetLibrary(root, create=True)
                    self.assertEqual(len(stages), 1)
                    self.assertEqual(stages[0].parent, root.parent)
                    self.assertNotEqual(stages[0], root)
                    self.assertEqual(encoded_length(stages[0].name), encoded_length(root.name))
                    AssetLibrary(root)
                    shutil.rmtree(root)

    def test_opener_cannot_pair_an_absent_marker_with_a_later_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp).resolve() / 'b'
            stage.mkdir(mode=0o700)
            database = stage / 'library.sqlite3'
            database.touch(mode=0o600)
            reject = AssetLibrary._reject_unpublished_stage

            def advance_creator(library, db, durable_required):
                reject(library, db, durable_required)
                # The opener saw the empty file. Try to commit the marker and
                # schema before that opener checks the settings table.
                with closing(sqlite3.connect(database, timeout=0)) as creator:
                    try:
                        creator.executescript("""
                            BEGIN IMMEDIATE;
                            CREATE TABLE creation_stage(name TEXT NOT NULL);
                            INSERT INTO creation_stage VALUES('b');
                            COMMIT;
                        """ + INDEX_SCHEMA)
                    except sqlite3.OperationalError as exc:
                        self.assertEqual(exc.sqlite_errorcode, sqlite3.SQLITE_BUSY)

            with patch.object(AssetLibrary, '_reject_unpublished_stage', advance_creator):
                with self.assertRaises(RigError):
                    AssetLibrary(stage)

    def test_invalid_stage_marker_cannot_select_a_host_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'library'
            library = AssetLibrary(root, create=True)
            with closing(sqlite3.connect(library.database)) as db, db:
                db.execute('CREATE TABLE creation_stage(name TEXT NOT NULL)')
                db.execute("INSERT INTO creation_stage VALUES('C:private')")
            with self.assertRaises(RigError) as failure:
                AssetLibrary(root)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_ROOT')
            self.assertNotIn('private', str(failure.exception.report))

    def test_unpublished_stage_rejects_ordinary_open_through_rename(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / 'x'
            stage = parent / 'b'
            connect = sqlite3.connect
            creator_calls = 0
            checked = []

            def intercept_connect(*args, **kwargs):
                nonlocal creator_calls
                creator_calls += 1
                if creator_calls in (2, 3):
                    if creator_calls == 3:
                        self.assertTrue((stage / 'records' / 'READY').exists())
                    with patch('asset_library.sqlite3.connect', connect):
                        with self.assertRaises(RigError) as opener:
                            AssetLibrary(stage)
                        self.assertEqual(opener.exception.report['code'], 'LIBRARY_ROOT')
                        self.assertNotIn(str(stage), str(opener.exception.report))
                        checked.append(creator_calls)
                    if creator_calls == 3:
                        raise sqlite3.OperationalError('private share')
                return connect(*args, **kwargs)

            with patch('random.SystemRandom.sample', return_value=['b']), \
                 patch('asset_library.sqlite3.connect', side_effect=intercept_connect):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertEqual(checked, [2, 3])
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_DATABASE')
            self.assertEqual(list(parent.iterdir()), [])

        # Also reject opening the stage after durability commits but before the final rename.
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / 'x'
            stage = parent / 'b'
            checked_before_rename = False

            def block_rename(src, dst):
                nonlocal checked_before_rename
                self.assertEqual(src, stage)
                self.assertEqual(dst, root)
                for candidate in (stage, stage / 'records' / '..'):
                    with self.assertRaises(RigError) as opener:
                        AssetLibrary(candidate)
                    self.assertEqual(opener.exception.report['code'], 'LIBRARY_ROOT')
                checked_before_rename = True
                raise FileExistsError('destination raced')

            with patch('random.SystemRandom.sample', return_value=['b']), \
                 patch('atomic_publish._rename_no_replace', side_effect=block_rename):
                with self.assertRaises(RigError) as failure:
                    AssetLibrary(root, create=True)
            self.assertTrue(checked_before_rename)
            self.assertEqual(failure.exception.report['code'], 'LIBRARY_ROOT')
            self.assertEqual(list(parent.iterdir()), [])

        # Publication remains openable immediately at rename, even if post-rename cleanup
        # is interrupted; normal creation clears the stage marker and preserves legacy opens.
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / 'x'
            connect = sqlite3.connect
            calls = 0

            def fail_after_rename(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise sqlite3.OperationalError('transient lock')
                return connect(*args, **kwargs)

            with patch('random.SystemRandom.sample', return_value=['b']), \
                 patch('asset_library.sqlite3.connect', side_effect=fail_after_rename):
                AssetLibrary(root, create=True)
            self.assertEqual(calls, 4)
            with closing(sqlite3.connect(root / 'library.sqlite3')) as db:
                self.assertIsNotNone(
                    db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='creation_stage'").fetchone()
                )
            reopened = AssetLibrary(root)
            self.assertTrue(reopened.storage_status()['durable'])

            # Normal creation removes the stage marker so renaming to the old stage name
            # and reopening as legacy both work.
            normal = parent / 'y'
            with patch('random.SystemRandom.sample', return_value=['c']):
                AssetLibrary(normal, create=True)
            with closing(sqlite3.connect(normal / 'library.sqlite3')) as db:
                self.assertIsNone(
                    db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='creation_stage'").fetchone()
                )
            renamed = parent / 'c'
            normal.rename(renamed)
            self.assertTrue(AssetLibrary(renamed).storage_status()['durable'])

            shutil.rmtree(renamed / 'records')
            with closing(sqlite3.connect(renamed / 'library.sqlite3')) as db, db:
                db.execute('DROP TABLE durability')
            self.assertFalse(AssetLibrary(renamed).storage_status()['durable'])

            legacy = parent / 'legacy'
            legacy.mkdir(mode=0o700)
            database = legacy / 'library.sqlite3'
            database.touch(mode=0o600)
            with closing(sqlite3.connect(database)) as db, db:
                db.executescript(INDEX_SCHEMA)
            self.assertFalse(AssetLibrary(legacy).storage_status()['durable'])

    def test_two_character_stage_space_is_used_before_growing(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            for char in 'abcdefghijklmnopqrstuvwxyz0123456789_-':
                if char != 'x':
                    (parent / char).mkdir()
            (parent / 'bb').mkdir()
            original = AssetLibrary._initialize

            def check_length(library, create):
                self.assertEqual(len(library.root.name), 2)
                original(library, create)

            # Sampling with replacement can hit the same occupied name
            # repeatedly, wasting the last byte of SQLite pathname space.
            for name in ('xx', 'x'):
                with self.subTest(name=name):
                    with patch('random.SystemRandom.choices', side_effect=lambda alphabet, k: ['b'] * k), \
                         patch.object(AssetLibrary, '_initialize', check_length):
                        AssetLibrary(parent / name, create=True)
                    AssetLibrary(parent / name)

    def test_crowded_short_parent_uses_longer_unique_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / 'x'
            occupied = set()
            for char in 'abcdefghijklmnopqrstuvwxyz0123456789_-':
                if char == 'x':
                    continue
                entry = parent / char
                entry.mkdir()
                occupied.add(entry)
            sentinel = parent / 'a' / 'keep'
            sentinel.write_bytes(b'preserved')

            stages = []
            initialize = AssetLibrary._initialize

            def record_stage(library, create):
                if create:
                    stages.append(library.root)
                return initialize(library, create)

            with patch.object(AssetLibrary, '_initialize', record_stage):
                AssetLibrary(root, create=True)
            self.assertEqual(len(stages), 1)
            self.assertEqual(stages[0].parent, parent)
            self.assertNotEqual(stages[0], root)
            self.assertGreater(len(stages[0].name), 1)
            self.assertEqual(sentinel.read_bytes(), b'preserved')
            self.assertEqual(set(parent.iterdir()), occupied | {root})
            self.assertTrue(AssetLibrary(root).storage_status()['durable'])

    if os.name == 'posix':
        def test_crowded_short_parent_near_sqlite_path_limit(self):
            with tempfile.TemporaryDirectory() as tmp:
                parent = Path(tmp).resolve()
                while (remaining := 479 - len(os.fsencode(parent))) > 0:
                    step = remaining if remaining <= 128 else 64
                    parent /= 'd' * (step - 1)
                    parent.mkdir()
                occupied = set()
                for char in 'abcdefghijklmnopqrstuvwxyz0123456789_-':
                    if char == 'x':
                        continue
                    entry = parent / char
                    entry.mkdir()
                    occupied.add(entry)

                root = parent / 'x'
                AssetLibrary(root, create=True)
                AssetLibrary(root)
                self.assertEqual(set(parent.iterdir()), occupied | {root})
