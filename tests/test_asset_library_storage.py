"""Actual durable storage, crash recovery, index loss and protected GC checks."""
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import traceback
import unittest
from contextlib import closing
from unittest.mock import patch

from asset_library import AssetLibrary, file_record, read_source_bytes
from asset_library_contracts import canonical_bytes, seal
from rig_errors import RigError
import test_asset_library as foundation_fixture


class StorageTests(unittest.TestCase):
    def setUp(self):
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library
        self.root = fixture.root

    def test_new_library_reports_exclusive_rename_failures(self):
        if not sys.platform.startswith('linux'):
            return
        import atomic_publish
        from test_atomic_unsupported import FailedOperation
        from unittest import mock
        for error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            library = mock.Mock(renameat2=FailedOperation(error))
            target = self.root / f'unsupported-{error}'
            with self.subTest(error=error), patch.object(atomic_publish.ctypes, 'CDLL', return_value=library):
                try:
                    AssetLibrary(target, create=True)
                except RigError as caught:
                    shown = [str(caught), json.dumps(caught.report), traceback.format_exc()]
                    self.assertEqual(caught.report['code'], 'LIBRARY_DURABILITY')
                    self.assertIsNone(caught.report['asset'])
                else:
                    self.fail('Expected library creation to fail')
                self.assertIn("This drive can't publish without the risk of replacing something", shown[0])
                self.assertIn('choose a folder on another drive', shown[0])
                if error == errno.ENOSYS:
                    self.assertIn('unavailable on this system', shown[0])
                for text in shown:
                    self.assertNotIn(target.name, text)
                    self.assertNotIn(self.root.name, text)

    def register(self):
        return self.fixture.register()

    def test_canonical_records_survive_total_index_loss_and_relocation(self):
        reference = self.register()
        self.library.update_annotations(reference, expected_revision=0, tags=['retained'], favorite=True, note='Original note')
        before = self.library.storage_status()
        renamed = self.root / 'moved'
        self.library.root.rename(renamed)
        (renamed / 'library.sqlite3').unlink()
        result = AssetLibrary.rebuild_index(renamed)
        recovered = AssetLibrary(renamed)
        self.assertEqual(result['snapshot'], before['snapshot'])
        self.assertEqual(recovered.resolve(reference), self.fixture.manifest)
        self.assertEqual(recovered.read_file(reference, 'mesh/triangle.obj'), self.fixture.mesh.read_bytes())
        self.assertEqual(recovered.annotations(reference)['note'], 'Original note')
        with self.assertRaises(RigError):
            AssetLibrary.rebuild_index(renamed)

    def test_real_process_exit_between_commit_record_and_sql_commit(self):
        manifest = self.root / 'manifest.json'
        manifest.write_bytes(canonical_bytes(self.fixture.manifest))
        sources = self.root / 'sources.json'
        sources.write_text(json.dumps({k: str(v) for k, v in self.fixture.sources.items()}))
        code = '''
import json, os, sys
from pathlib import Path
from asset_library import AssetLibrary
library=AssetLibrary(sys.argv[1])
original=library.storage.append
def crash(*args,**kwargs):
    original(*args,**kwargs)
    os._exit(23)
library.storage.append=crash
library.register(json.loads(Path(sys.argv[2]).read_text()),json.loads(Path(sys.argv[3]).read_text()))
'''
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
        child = subprocess.run([sys.executable, '-c', code, str(self.library.root), str(manifest), str(sources)], env=env, timeout=20)
        self.assertEqual(child.returncode, 23)
        reference = dict(id='triangle', version='1.0.0', sha256=self.fixture.manifest['manifest_sha256'])
        reopened = AssetLibrary(self.library.root)
        with self.assertRaises(RigError):
            reopened.resolve(reference)
        receipt = reopened.recover()
        self.assertEqual(receipt['versions'], 1)
        self.assertEqual(reopened.resolve(reference), self.fixture.manifest)

    def test_annotation_split_requires_recovery_before_conflicting_retry(self):
        reference = self.register()
        original = self.library.storage.append
        def failed_commit(*args, **kwargs):
            original(*args, **kwargs)
            raise OSError('simulated loss after durable commit')
        with patch.object(self.library.storage, 'append', failed_commit):
            with self.assertRaises(OSError):
                self.library.update_annotations(reference, expected_revision=0, tags=['first'], favorite=False, note='survives')
        with self.assertRaises(RigError):
            self.library.update_annotations(reference, expected_revision=0, tags=['different'], favorite=False, note='conflict')
        self.library.recover()
        self.assertEqual(self.library.annotations(reference)['note'], 'survives')
        self.assertEqual(self.library.annotations(reference)['revision'], 1)

    def test_gc_retains_every_version_dependency_source_and_staging_file(self):
        reference = self.register()
        second = deepcopy(self.fixture.manifest)
        second['identity']['id'] = 'dependent'
        second['dependencies'] = [dict(target=reference, purpose='mesh', required=True,
                                       origin='authored', relationship='direct', capabilities=[])]
        dependent = self.library.register(seal(second), self.fixture.sources)
        staged = self.library.storage.root / 'staging' / 'interrupted-worker-data'
        staged.write_bytes(b'owned active or interrupted staging; never infer deletable')
        orphan = b'Uncommitted byte payload'
        digest = hashlib.sha256(orphan).hexdigest()
        self.library.storage._publish(self.library.storage.root / 'blobs', digest, orphan)
        plan = self.library.analyze_gc()
        self.assertEqual(plan['candidates'], [dict(sha256=digest, bytes=len(orphan))])
        self.assertEqual(plan['protected_versions'], 2)
        result = self.library.apply_gc(plan)
        self.assertEqual(result['deleted'], 1)
        self.assertTrue(staged.exists())
        self.assertEqual(self.library.resolve(dependent)['identity']['id'], 'dependent')
        self.assertEqual(self.library.read_file(reference, 'source/license.txt'), self.fixture.license.read_bytes())

    def test_gc_rejects_modified_and_concurrently_stale_plans(self):
        self.register()
        plan = self.library.analyze_gc()
        tampered = deepcopy(plan)
        tampered['protected_versions'] = 0
        with self.assertRaises(RigError):
            self.library.apply_gc(tampered)
        revised = deepcopy(self.fixture.manifest)
        revised['version'] = '2.0.0'
        self.library.register(seal(revised), self.fixture.sources)
        with self.assertRaises(RigError):
            self.library.apply_gc(plan)

    def test_corrupt_canonical_payload_prevents_rebuild_without_mutating_index(self):
        reference = self.register()
        path = self.library.storage.root / 'blobs' / self.fixture.files[0]['sha256']
        path.write_bytes(b'corrupt')
        with self.assertRaises(RigError):
            self.library.recover()
        # A failed rebuild leaves the existing index transaction intact, but
        # public resolution still reports the corrupted canonical authority.
        with closing(sqlite3.connect(self.library.database)) as db:
            payload = db.execute('SELECT payload FROM blobs WHERE sha256=?', (self.fixture.files[0]['sha256'],)).fetchone()[0]
        self.assertEqual(payload, self.fixture.mesh.read_bytes())
        with self.assertRaises(RigError):
            self.library.resolve(reference)

    def test_gc_rejects_symlink_and_hardlink_aliases(self):
        self.register()
        external = self.root / 'unrelated'
        external.write_bytes(b'unrelated')
        name = hashlib.sha256(external.read_bytes()).hexdigest()
        path = self.library.storage.root / 'blobs' / name
        try:
            path.symlink_to(external)
        except (OSError, NotImplementedError) as exc:
            self.skipTest('Actual symlink creation unavailable: ' + str(exc))
        with self.assertRaises((RigError, OSError)):
            self.library.analyze_gc()
        path.unlink()
        os.link(external, path)
        with self.assertRaises(RigError):
            self.library.analyze_gc()
        self.assertEqual(external.read_bytes(), b'unrelated')

    def test_legacy_upgrade_preserves_exact_latest_annotations(self):
        reference = self.register()
        self.library.update_annotations(reference, expected_revision=0, tags=['old'], favorite=False, note='before migration')
        shutil.rmtree(self.library.storage.root)
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DROP TABLE durability')
        legacy = AssetLibrary(self.library.root)
        self.assertFalse(legacy.storage_status()['durable'])
        legacy.upgrade_storage()
        legacy.database.unlink()
        AssetLibrary.rebuild_index(legacy.root)
        reopened = AssetLibrary(legacy.root)
        self.assertEqual(reopened.annotations(reference)['revision'], 1)
        self.assertEqual(reopened.annotations(reference)['note'], 'before migration')
        self.assertEqual(reopened.read_own_file(reference, 'mesh/triangle.obj'), self.fixture.mesh.read_bytes())

    def legacy_handles(self):
        reference = self.register()
        shutil.rmtree(self.library.storage.root)
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DROP TABLE durability')
        return reference, [AssetLibrary(self.library.root) for _ in range(3)]

    def test_preupgrade_handles_publish_versions_and_annotations_durably(self):
        reference, (migrator, old_writer, old_annotations) = self.legacy_handles()
        migrator.upgrade_storage()
        manifest = deepcopy(self.fixture.manifest)
        manifest['version'] = '2.0.0'
        newer = old_writer.register(seal(manifest), self.fixture.sources)
        old_annotations.update_annotations(reference, expected_revision=0, tags=['retained'],
                                           favorite=True, note='after another handle migrated')
        migrator.recover()
        self.assertEqual(migrator.resolve(newer), seal(manifest))
        self.assertEqual(migrator.annotations(reference)['note'], 'after another handle migrated')
        self.assertTrue(old_writer.storage_status()['durable'])
        # A second explicit upgrade on a pre-upgrade handle is idempotent.
        untouched = AssetLibrary(self.library.root)
        self.assertEqual(untouched.upgrade_storage()['versions'], 2)

    def test_preupgrade_readers_cannot_hide_damaged_canonical_payloads(self):
        reference, handles = self.legacy_handles()
        stale_readers = [AssetLibrary(self.library.root) for _ in range(4)]
        handles[0].upgrade_storage()
        digest = self.fixture.files[0]['sha256']
        (handles[0].storage.root / 'blobs' / digest).write_bytes(b'damaged')
        for stale, name in zip(stale_readers, ('resolve', 'inspect', 'read_file', 'read_own_file')):
            # Each handle was opened before the ordinary migration.
            with self.subTest(api=name), self.assertRaises(RigError):
                method = getattr(stale, name)
                if name.startswith('read_'):
                    method(reference, 'mesh/triangle.obj')
                else:
                    method(reference)

    def test_writer_waiting_for_migration_refreshes_mode_after_lock(self):
        from asset_library_storage import Storage
        reference, (migrator, old_writer, old_annotations) = self.legacy_handles()
        migration_ready, release, writer_started = (threading.Event() for _ in range(3))
        failures, result = [], []
        original_ready = Storage.ready
        original_begin = old_writer._begin_writer
        def paused_ready(storage):
            original_ready(storage)
            migration_ready.set()
            if not release.wait(5):
                raise RuntimeError('migration release timed out')
        def waiting_begin(db):
            writer_started.set()
            original_begin(db)
        def migrate():
            try:
                migrator.upgrade_storage()
            except BaseException as exc:
                failures.append(exc)
        def publish():
            try:
                manifest = deepcopy(self.fixture.manifest)
                manifest['version'] = '2.0.0'
                result.append(old_writer.register(seal(manifest), self.fixture.sources))
                old_annotations.update_annotations(reference, expected_revision=0, tags=[],
                                                   favorite=False, note='waited migration')
            except BaseException as exc:
                failures.append(exc)
        with patch.object(Storage, 'ready', paused_ready), patch.object(old_writer, '_begin_writer', waiting_begin):
            a = threading.Thread(target=migrate)
            b = threading.Thread(target=publish)
            a.start()
            try:
                self.assertTrue(migration_ready.wait(5))
                b.start()
                self.assertTrue(writer_started.wait(5))
            finally:
                release.set()
                a.join(10)
                if b.ident is not None:
                    b.join(10)
        self.assertFalse(a.is_alive() or b.is_alive())
        self.assertEqual(failures, [])
        migrator.recover()
        self.assertEqual(migrator.resolve(result[0])['version'], '2.0.0')
        self.assertEqual(migrator.annotations(reference)['note'], 'waited migration')

    def test_verified_own_reads_and_exact_blob_repair(self):
        reference = self.register()
        self.assertEqual(self.library.list_references(), [reference])
        self.assertEqual(self.library.inspect(reference), self.fixture.manifest)
        digest = self.fixture.files[0]['sha256']
        payload = self.fixture.mesh.read_bytes()
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DELETE FROM blobs WHERE sha256=?', (digest,))
        with self.assertRaises(RigError):
            self.library.read_own_file(reference, 'mesh/triangle.obj')
        self.library.recover_blob(digest, payload, expected_bytes=len(payload))
        self.assertEqual(self.library.read_own_file(reference, 'mesh/triangle.obj'), payload)
        with self.assertRaises(RigError):
            self.library.recover_blob(digest, payload, expected_bytes=len(payload))

    def test_portable_backup_reopens_without_original_and_never_overwrites(self):
        reference = self.register()
        self.library.update_annotations(reference, expected_revision=0, tags=['portable'], favorite=True, note='retained')
        destination = self.root / 'backup'
        receipt = self.library.backup(destination)
        original = self.library.root
        original.rename(self.root / 'original-offline')
        restored = AssetLibrary(destination)
        self.assertEqual(restored.resolve(reference), self.fixture.manifest)
        self.assertEqual(restored.annotations(reference)['note'], 'retained')
        self.assertEqual(restored.storage_status()['snapshot'], receipt['snapshot'])
        empty = self.root / 'existing-empty'
        empty.mkdir()
        with self.assertRaises(RigError):
            restored.backup(empty)
        self.assertEqual(list(empty.iterdir()), [])

    def test_append_only_events_cas_backup_and_index_recovery(self):
        self.register()
        first = self.library.append_event('lifecycle.triangle', expected_revision=0,
                                           document={'kind': 'pin', 'owner': 'project-1'})
        self.assertEqual(first['revision'], 1)
        with self.assertRaises(RigError):
            self.library.append_event('lifecycle.triangle', expected_revision=0, document={'kind': 'unpin'})
        second = self.library.append_event('lifecycle.triangle', expected_revision=1, document={'kind': 'retire'})
        self.library.database.unlink()
        AssetLibrary.rebuild_index(self.library.root)
        self.assertEqual(AssetLibrary(self.library.root).events('lifecycle.triangle'), [first, second])
        with self.assertRaises(RigError):
            self.library.append_event('../escape', expected_revision=0, document={})

    def test_readers_wait_for_active_durable_annotation_and_event_commits(self):
        reference = self.register()
        for kind in ('annotation', 'event'):
            with self.subTest(kind=kind):
                committed = threading.Event()
                release = threading.Event()
                reader_started = threading.Event()
                results = []
                errors = []
                original = self.library.storage.append
                def paused(*args, **kwargs):
                    original(*args, **kwargs)
                    committed.set()
                    self.assertTrue(release.wait(5))
                def writer():
                    try:
                        if kind == 'annotation':
                            self.library.update_annotations(reference, expected_revision=0, tags=[], favorite=False, note='committed')
                        else:
                            self.library.append_event('concurrency', expected_revision=0, document={'ok': True})
                    except BaseException as error:
                        errors.append(error)
                def reader():
                    reader_started.set()
                    try:
                        results.append(self.library.annotations(reference) if kind == 'annotation' else self.library.events('concurrency'))
                    except BaseException as error:
                        errors.append(error)
                with patch.object(self.library.storage, 'append', paused):
                    a = threading.Thread(target=writer)
                    a.start()
                    self.assertTrue(committed.wait(5))
                    b = threading.Thread(target=reader)
                    b.start()
                    self.assertTrue(reader_started.wait(5))
                    b.join(.1)
                    release.set()
                    a.join(5)
                    b.join(5)
                self.assertFalse(a.is_alive() or b.is_alive())
                self.assertEqual(errors, [])
                self.assertTrue(results)


    def version(self, number):
        manifest = deepcopy(self.fixture.manifest)
        manifest['version'] = number
        return seal(manifest)

    def test_index_only_history_blocks_writes_and_recovery_instead_of_being_discarded(self):
        self.register()
        # Mimic a pre-durability writer on the same root: SQLite rows only.
        with patch.object(self.library.storage, 'append', lambda *a, **k: None), \
                patch.object(self.library.storage, 'check_projection', lambda *a, **k: None):
            orphan = self.library.register(self.version('2.0.0'), self.fixture.sources)
        with self.assertRaises(RigError) as raised:
            self.library.register(self.version('3.0.0'), self.fixture.sources)
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        with self.assertRaises(RigError):
            self.library.recover()
        self.assertIn(orphan, self.library.list_references())
        with self.assertRaises(RigError):
            self.library.resolve(orphan)

    def test_gc_refuses_while_index_only_version_depends_on_orphan_blobs(self):
        reference = self.register()
        storage = self.library.storage
        # An interrupted registration leaves canonical blobs with no commit.
        for f in self.fixture.files:
            path = storage.root / 'blobs' / f['sha256']
            payload = path.read_bytes()
            path.unlink()
            storage._publish(storage.root / 'blobs', f['sha256'], payload)
        commits = sorted((storage.root / 'commits').iterdir())
        stale_plan = self.library.analyze_gc()
        self.assertEqual(stale_plan['candidates'], [])
        for path in commits:
            path.unlink()
        # Commit records lost while the index survives: every blob is now
        # unreachable canonically but still required by an indexed version.
        for operation in (self.library.analyze_gc, lambda: self.library.apply_gc(stale_plan)):
            with self.subTest(operation=operation), self.assertRaises(RigError) as raised:
                operation()
            self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        for f in self.fixture.files:
            self.assertTrue((storage.root / 'blobs' / f['sha256']).exists())
        self.assertIn(reference, self.library.list_references())
        with self.assertRaises(RigError):
            self.library.inspect(reference)

    def test_gc_refuses_index_only_version_sharing_uncommitted_blobs(self):
        # Interrupted durable registration: blobs published, no commit record.
        def interrupted(record, payloads=()):
            for digest, payload in dict(payloads).items():
                self.library.storage._publish(self.library.storage.root / 'blobs', digest, payload)
            raise OSError('interrupted after blob publication')
        with patch.object(self.library.storage, 'append', interrupted):
            with self.assertRaises(OSError):
                self.register()
        self.assertEqual(len(self.library.analyze_gc()['candidates']), len(self.fixture.files))
        # A pre-durability writer then records the same bytes in SQLite only.
        with patch.object(self.library.storage, 'append', lambda *a, **k: None), \
                patch.object(self.library.storage, 'check_projection', lambda *a, **k: None):
            other = self.library.register(self.version('9.0.0'), self.fixture.sources)
        with self.assertRaises(RigError) as raised:
            self.library.analyze_gc()
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertIn(other, self.library.list_references())
        with self.assertRaises(RigError):
            self.library.resolve(other)

    def test_missing_canonical_blob_is_a_typed_durability_error(self):
        reference = self.register()
        (self.library.storage.root / 'blobs' / self.fixture.files[0]['sha256']).unlink()
        for operation in (lambda: self.library.resolve(reference),
                          lambda: self.library.inspect(reference),
                          self.library.recover):
            with self.subTest(operation=operation), self.assertRaises(RigError) as raised:
                operation()
            self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')

    def test_storage_filesystem_errors_are_typed(self):
        import errno
        from asset_library_storage import Storage
        reference = self.register()
        def denied(*_args, **_kwargs):
            raise OSError(errno.EIO, 'Input/output error')
        manifest = self.version('2.0.0')
        with patch.object(Path, 'iterdir', denied):
            with self.assertRaises(RigError) as raised:
                self.library.storage.append(dict(schema_version=1, kind='version', value=manifest))
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        orphan = b'Uncommitted unreachable payload'
        digest = hashlib.sha256(orphan).hexdigest()
        self.library.storage._publish(self.library.storage.root / 'blobs', digest, orphan)
        plan = self.library.analyze_gc()
        with patch.object(Path, 'unlink', denied):
            with self.assertRaises(RigError) as raised:
                self.library.apply_gc(plan)
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        # A failing staging cleanup must not replace the typed publish error.
        import asset_library_storage
        def full(_fd):
            raise OSError(errno.ENOSPC, 'No space left on device')
        with patch.object(asset_library_storage.os, 'fsync', full), patch.object(Path, 'unlink', denied):
            with self.assertRaises(RigError) as raised:
                self.library.storage._publish(self.library.storage.root / 'blobs', 'f' * 64, b'payload')
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertIsInstance(self.library.storage, Storage)
        self.assertEqual(self.library.resolve(reference), self.fixture.manifest)

    def test_crash_after_ready_before_flag_keeps_stale_handles_durable_and_upgrade_finishes(self):
        from asset_library_storage import Storage
        reference, (migrator, old_writer, _unused) = self.legacy_handles()
        original_ready = Storage.ready
        def crash_after_ready(storage):
            original_ready(storage)
            raise RuntimeError('simulated crash before durability flag commit')
        with patch.object(Storage, 'ready', crash_after_ready):
            with self.assertRaises(RuntimeError):
                migrator.upgrade_storage()
        with closing(sqlite3.connect(self.library.database)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='durability'").fetchone())
        newer = old_writer.register(self.version('2.0.0'), self.fixture.sources)
        self.assertIsNotNone(old_writer.storage)
        fresh = AssetLibrary(self.library.root)
        fresh.register(self.version('3.0.0'), self.fixture.sources)
        status = fresh.upgrade_storage()
        self.assertEqual(status['versions'], 3)
        with closing(sqlite3.connect(self.library.database)) as db:
            self.assertEqual(db.execute('SELECT canonical FROM durability').fetchall(), [(1,)])
        fresh.recover()
        self.assertEqual(fresh.resolve(newer)['version'], '2.0.0')
        self.assertEqual(fresh.resolve(reference), self.fixture.manifest)

    def test_index_only_annotation_and_event_rows_block_recovery(self):
        reference = self.register()
        with patch.object(self.library.storage, 'append', lambda *a, **k: None):
            self.library.update_annotations(reference, expected_revision=0, tags=['index-only'], favorite=False, note='only in SQLite')
        with self.assertRaises(RigError):
            self.library.recover()
        with closing(sqlite3.connect(self.library.database)) as db:
            self.assertEqual(db.execute('SELECT revision FROM annotations').fetchone(), (1,))
        other = foundation_fixture.AssetLibraryTests()
        other.setUp()
        self.addCleanup(other.doCleanups)
        other.register()
        with closing(sqlite3.connect(other.library.database)) as db, db:
            db.execute('INSERT INTO asset_events VALUES(?,?,?)', ('lifecycle', 1, canonical_bytes({'kind': 'pin'})))
        with self.assertRaises(RigError):
            other.library.recover()
        with closing(sqlite3.connect(other.library.database)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM asset_events').fetchone(), (1,))

    def test_upgrade_completes_layout_left_by_interrupted_migration(self):
        reference, (migrator, *_rest) = self.legacy_handles()
        (self.library.root / 'records').mkdir(mode=0o700)
        status = migrator.upgrade_storage()
        self.assertTrue(status['durable'])
        self.assertEqual(AssetLibrary(self.library.root).resolve(reference), self.fixture.manifest)

    def test_incomplete_layout_is_a_typed_durability_error(self):
        self.register()
        (self.library.storage.root / 'staging').rmdir()
        with self.assertRaises(RigError) as raised:
            AssetLibrary(self.library.root)
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')

    def test_disk_full_during_publication_is_typed_and_rolls_back(self):
        import errno
        import asset_library_storage
        def full(_fd):
            raise OSError(errno.ENOSPC, 'No space left on device')
        with patch.object(asset_library_storage.os, 'fsync', full):
            with self.assertRaises(RigError) as raised:
                self.register()
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertEqual(self.library.list_references(), [])
        self.assertEqual(list((self.library.storage.root / 'staging').iterdir()), [])

    def test_registration_retries_directory_sync_for_reused_blob(self):
        from asset_library_storage import _sync_directory
        directory = self.library.storage.root / 'blobs'

        def fail_blob_sync(path):
            if path == directory:
                raise OSError('simulated failure after blob rename')
            _sync_directory(path)

        for _ in range(2):
            with patch('asset_library_storage._sync_directory', side_effect=fail_blob_sync):
                with self.assertRaises(RigError) as raised:
                    self.register()
            self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
            self.assertEqual(self.library.list_references(), [])
            self.assertEqual(len(list(directory.iterdir())), 1)
        self.assertEqual(self.library.resolve(self.register()), self.fixture.manifest)

    def test_upgrade_retries_directory_sync_for_published_ready_marker(self):
        from asset_library_storage import _sync_directory
        reference, (migrator, stale, *_rest) = self.legacy_handles()
        records = self.library.root / 'records'
        marker = records / 'READY'

        def fail_ready_sync(path):
            if path == records and marker.exists():
                raise OSError('simulated failure after marker rename')
            _sync_directory(path)

        def append_during_migration():
            stale.append_event('lifecycle', expected_revision=0, document={'kind': 'pin'})

        for operation in (migrator.upgrade_storage, append_during_migration, stale.upgrade_storage):
            with patch('asset_library_storage._sync_directory', side_effect=fail_ready_sync):
                with self.assertRaises(RigError) as raised:
                    operation()
            self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
            self.assertTrue(marker.is_file())
            with closing(sqlite3.connect(self.library.database)) as db:
                self.assertFalse(stale._durable_flag(db))
                self.assertEqual(db.execute('SELECT COUNT(*) FROM asset_events').fetchone(), (0,))
        self.assertTrue(stale.upgrade_storage()['durable'])
        self.assertEqual(stale.resolve(reference), self.fixture.manifest)

    def test_rebuild_index_requires_sync_of_published_ready_marker(self):
        from asset_library_storage import _sync_directory
        reference, (migrator, *_rest) = self.legacy_handles()
        records = self.library.root / 'records'
        marker = records / 'READY'

        def fail_ready_sync(path):
            if path == records and marker.exists():
                raise OSError('simulated failure after marker rename')
            _sync_directory(path)

        with patch('asset_library_storage._sync_directory', side_effect=fail_ready_sync):
            with self.assertRaises(RigError):
                migrator.upgrade_storage()
            self.assertTrue(marker.is_file())
            self.library.database.unlink()
            with self.assertRaises(RigError) as raised:
                AssetLibrary.rebuild_index(self.library.root)
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertFalse(self.library.database.exists())
        self.assertEqual(list(self.library.root.glob('.index-recovery-*')), [])

        AssetLibrary.rebuild_index(self.library.root)
        self.assertEqual(AssetLibrary(self.library.root).resolve(reference), self.fixture.manifest)

    def test_recovery_syncs_published_commit_before_indexing_it(self):
        from asset_library_storage import _sync_directory
        directory = self.library.storage.root / 'commits'

        def fail_commit_sync(path):
            if path == directory:
                raise OSError('simulated failure after commit rename')
            _sync_directory(path)

        with patch('asset_library_storage._sync_directory', side_effect=fail_commit_sync):
            with self.assertRaises(RigError):
                self.register()
            self.assertEqual(len(list(directory.iterdir())), 1)
            with self.assertRaises(RigError):
                self.library.recover()
        self.assertEqual(self.library.list_references(), [])
        self.assertEqual(self.library.recover()['versions'], 1)

    def test_verified_reads_require_exact_canonical_version_commit(self):
        reference = self.register()
        commit, = (self.library.storage.root / 'commits').iterdir()
        payload = commit.read_bytes()
        operations = (
            lambda: self.library.resolve(reference),
            lambda: self.library.inspect(reference),
            lambda: self.library.inspect(reference, verify_payloads=False),
            lambda: self.library.read_file(reference, 'mesh/triangle.obj'),
            lambda: self.library.read_own_file(reference, 'mesh/triangle.obj'),
        )
        commit.unlink()
        for damage in ('missing', 'substituted'):
            if damage == 'substituted':
                commit.write_bytes(payload.replace(b'"kind":"version"', b'"kind":"invalid"'))
            for operation in operations:
                with self.subTest(damage=damage, operation=operation), self.assertRaises(RigError) as raised:
                    operation()
                self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        commit.write_bytes(payload)
        self.assertEqual(self.library.resolve(reference), self.fixture.manifest)

    def test_backup_rejects_index_only_event_history(self):
        self.register()
        first = self.library.append_event('lifecycle', expected_revision=0, document={'kind': 'pin'})
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('INSERT INTO asset_events VALUES(?,?,?)',
                       ('lifecycle', 2, canonical_bytes({'kind': 'retire'})))
        destination = self.root / 'backup'
        with self.assertRaises(RigError) as raised:
            self.library.backup(destination)
        self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob('.backup-backup-*')), [])
        with closing(sqlite3.connect(self.library.database)) as db, db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM asset_events').fetchone(), (2,))
            db.execute('DELETE FROM asset_events WHERE revision=2')
        self.library.backup(destination)
        self.assertEqual(AssetLibrary(destination).events('lifecycle'), [first])

    def test_prefetched_legacy_handles_refresh_for_durable_operations(self):
        reference, (migrator, *_rest) = self.legacy_handles()
        recover, append, analyze, apply, backup = [AssetLibrary(self.library.root) for _ in range(5)]
        migrator.upgrade_storage()
        event = append.append_event('lifecycle', expected_revision=0, document={'kind': 'pin'})
        plan = analyze.analyze_gc()
        self.assertEqual(apply.apply_gc(plan)['deleted'], 0)
        destination = self.root / 'backup'
        backup.backup(destination)
        self.assertEqual(recover.recover()['versions'], 1)
        restored = AssetLibrary(destination)
        for handle in (recover, restored):
            self.assertEqual(handle.resolve(reference), self.fixture.manifest)
            self.assertEqual(handle.events('lifecycle'), [event])

    def test_verified_reads_share_access_while_writer_lock_is_held(self):
        reference = self.register()
        with closing(sqlite3.connect(self.library.database, timeout=0)) as writer:
            writer.execute('BEGIN IMMEDIATE')
            reader = AssetLibrary(self.library.root)
            self.assertEqual(reader.resolve(reference), self.fixture.manifest)
            self.assertEqual(reader.inspect(reference), self.fixture.manifest)
            self.assertEqual(reader.read_own_file(reference, 'mesh/triangle.obj'), self.fixture.mesh.read_bytes())
            writer.rollback()

    def test_verified_reads_work_on_read_only_database(self):
        reference = self.register()
        os.chmod(self.library.database, 0o400)
        self.addCleanup(os.chmod, self.library.database, 0o600)
        self.assertEqual(self.library.resolve(reference), self.fixture.manifest)
        self.assertEqual(self.library.read_file(reference, 'mesh/triangle.obj'), self.fixture.mesh.read_bytes())


class PathFreeFailureTests(unittest.TestCase):
    """Opening and reading failures are typed and never show a local path."""

    def setUp(self):
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library
        self.private = fixture.root / 'private-marker'
        self.private.mkdir(mode=0o700)

    def assert_path_free(self, code, operation, *, asset=None):
        try:
            operation()
        except RigError as error:
            shown = [str(error), json.dumps(error.report), traceback.format_exc()]
            self.assertEqual(error.report['code'], code)
            self.assertEqual(error.report['asset'], asset)
        else:
            self.fail('The operation must fail')
        for text in shown:
            self.assertNotIn('private-marker', text)
            self.assertNotIn(self.fixture.root.name, text)
        return shown[0]

    def denied(self, method, name):
        """Fail one Path method as the host would, for paths with this name."""
        original = getattr(Path, method)
        def fail(path, *args, **kwargs):
            if path.name == name:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return original(path, *args, **kwargs)
        return patch.object(Path, method, fail)

    def test_missing_or_invalid_roots_are_typed(self):
        plain = self.private / 'file'
        plain.write_bytes(b'not a directory')
        for root in (self.private / 'absent', self.private / 'absent' / 'library',
                     plain, plain / 'library', self.private / 'null\0byte'):
            for operation in (AssetLibrary, AssetLibrary.rebuild_index):
                with self.subTest(root=root.name, operation=operation):
                    self.assert_path_free('LIBRARY_ROOT', lambda: operation(root))
        message = self.assert_path_free('LIBRARY_ROOT', lambda: AssetLibrary(self.private / 'absent'))
        self.assertIn(os.strerror(errno.ENOENT), message)

    def test_creation_failures_are_typed(self):
        self.assert_path_free('LIBRARY_ROOT', lambda: AssetLibrary(self.private, create=True))
        self.assert_path_free('LIBRARY_ROOT', lambda: AssetLibrary(self.private / 'absent' / 'library', create=True))
        original = os.open
        def denied(path, *args, **kwargs):
            if Path(path).name == 'library.sqlite3':
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return original(path, *args, **kwargs)
        with patch('asset_library.os.open', denied):
            self.assert_path_free('LIBRARY_DATABASE', lambda: AssetLibrary(self.private / 'new', create=True))

    def test_deleted_or_unreadable_libraries_are_typed(self):
        reference = self.fixture.register()
        root = self.private / 'library'
        self.library.root.rename(root)
        library = AssetLibrary(root)
        def operations():
            return (lambda: AssetLibrary(root), lambda: library.resolve(reference),
                    library.list_references, library.storage_status)
        for name, code in (('library', 'LIBRARY_ROOT'), ('library.sqlite3', 'LIBRARY_DATABASE')):
            with self.denied('lstat', name):
                for operation in operations():
                    self.assert_path_free(code, operation)
        with self.denied('exists', 'READY'):
            self.assert_path_free('LIBRARY_STORAGE', lambda: AssetLibrary(root))
        with self.denied('iterdir', 'commits'):
            self.assert_path_free('LIBRARY_DURABILITY', library.storage_status)
        with self.denied('iterdir', 'staging'):
            self.assert_path_free('LIBRARY_STORAGE', library.storage_status)
        with patch('asset_library.sqlite3.connect',
                   side_effect=sqlite3.OperationalError('unable to open database file')):
            for operation in operations():
                self.assert_path_free('LIBRARY_DATABASE', operation)
        self.assertEqual(library.resolve(reference), self.fixture.manifest)

        library.database.write_bytes(b'damaged index ' * 512)
        for operation in operations():
            self.assert_path_free('LIBRARY_STORAGE', operation)
        library.database.unlink()
        for operation in operations():
            self.assert_path_free('LIBRARY_DATABASE', operation)
        shutil.rmtree(root)
        for operation in operations():
            self.assert_path_free('LIBRARY_ROOT', operation)

    def test_damaged_storage_layout_and_publication_do_not_show_paths(self):
        root = self.private / 'library'
        library = AssetLibrary(root, create=True)
        full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(root))
        with patch('asset_library_storage.tempfile.mkstemp', side_effect=full):
            self.assert_path_free('LIBRARY_DURABILITY', lambda: library.storage._publish(
                library.storage.root / 'blobs', 'f' * 64, b'payload'))
        with self.denied('mkdir', 'records'):
            self.assert_path_free('LIBRARY_DURABILITY', lambda: AssetLibrary(self.private / 'new', create=True))
        (root / 'records' / 'staging').rmdir()
        self.assert_path_free('LIBRARY_DURABILITY', lambda: AssetLibrary(root))

    def test_backup_and_index_recovery_failures_are_typed(self):
        self.fixture.register()
        self.assert_path_free('LIBRARY_PATH', lambda: self.library.backup(self.private / 'null\0backup'))
        self.assert_path_free('LIBRARY_PATH', lambda: self.library.backup(self.private / 'absent' / 'backup'))
        # Python before 3.13 reports a symlink loop as RuntimeError.
        loop = RuntimeError('Symlink loop from ' + repr(str(self.private)))
        with patch.object(Path, 'resolve', side_effect=loop):
            self.assert_path_free('LIBRARY_PATH', lambda: self.library.backup(self.private / 'backup'))
        full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(self.private))
        with patch('tempfile.mkdtemp', side_effect=full):
            self.assert_path_free('LIBRARY_STORAGE', lambda: self.library.backup(self.private / 'backup'))
        self.assertEqual(list(self.private.iterdir()), [])
        root = self.private / 'library'
        self.library.root.rename(root)
        (root / 'library.sqlite3').unlink()
        with patch('atomic_publish._rename_no_replace', side_effect=full):
            self.assert_path_free('LIBRARY_STORAGE', lambda: AssetLibrary.rebuild_index(root))
        self.assertEqual(AssetLibrary.rebuild_index(root)['versions'], 1)

    def test_staged_index_sqlite_full_is_typed_for_rebuild_and_backup(self):
        def fill_disk(storage, db):
            pages = db.execute('PRAGMA page_count').fetchone()[0]
            db.execute('PRAGMA max_page_count = %d' % pages)
            db.execute('CREATE TABLE fill_disk(data BLOB)')
            db.execute('INSERT INTO fill_disk VALUES(zeroblob(1048576))')

        with patch('asset_library_storage.Storage.rebuild', fill_disk):
            message = self.assert_path_free('LIBRARY_STORAGE', lambda: self.library.backup(self.private / 'backup'))
            self.assertIn('SQLITE_FULL', message)
            self.assertEqual(list(self.private.iterdir()), [])
            self.library.database.unlink()
            message = self.assert_path_free('LIBRARY_STORAGE', lambda: AssetLibrary.rebuild_index(self.library.root))
            self.assertIn('SQLITE_FULL', message)
            self.assertEqual(list(self.library.root.glob('.index-recovery-*')), [])
            self.assertFalse(self.library.database.exists())

    def test_failed_cleanup_preserves_primary_error(self):
        primary = RigError('LIBRARY_CORRUPT', 'First failure')
        denied = PermissionError(errno.EACCES, 'cleanup failed', str(self.private))
        with patch('asset_library_storage.Storage.rebuild', side_effect=primary), \
             patch('shutil.rmtree', side_effect=denied):
            self.assert_path_free('LIBRARY_CORRUPT', lambda: self.library.backup(self.private / 'backup'))
        for stage in self.private.iterdir():
            shutil.rmtree(stage)
        self.library.database.unlink()
        original_unlink = Path.unlink
        def fail_unlink(path, *args, **kwargs):
            if path.name.startswith('.index-recovery-'):
                raise denied
            return original_unlink(path, *args, **kwargs)
        with patch('asset_library_storage.Storage.rebuild', side_effect=primary), \
             patch.object(Path, 'unlink', fail_unlink):
            self.assert_path_free('LIBRARY_CORRUPT', lambda: AssetLibrary.rebuild_index(self.library.root))

    def test_network_share_authority_is_not_reported(self):
        original = Path.as_uri
        def share_uri(path):
            if path == self.library.database:
                return 'file://private-marker/share/library.sqlite3'
            return original(path)
        failure = sqlite3.OperationalError('invalid uri authority: private-marker')
        with patch.object(Path, 'as_uri', share_uri), \
             patch('asset_library.sqlite3.connect', side_effect=failure):
            self.assert_path_free('LIBRARY_DATABASE', lambda: AssetLibrary(self.library.root))

    def test_metadata_checks_do_not_repeat_lstat(self):
        original = Path.is_symlink
        checked = {self.library.root, self.library.storage.root,
                   *(self.library.storage.root / part for part in ('blobs', 'commits', 'staging'))}
        def fail_second_lookup(path):
            if path in checked:
                raise PermissionError(errno.EACCES, 'metadata denied', str(path))
            return original(path)
        with patch.object(Path, 'is_symlink', fail_second_lookup):
            AssetLibrary(self.library.root)
            self.library.storage._check()
            self.library.list_references()
        with self.denied('lstat', 'records'):
            self.assert_path_free('LIBRARY_DURABILITY', self.library.storage._check)
        with self.denied('lstat', self.library.root.name):
            self.assert_path_free('LIBRARY_ROOT', lambda: AssetLibrary(self.library.root))
            self.assert_path_free('LIBRARY_ROOT', self.library.list_references)

    def test_source_pathlike_conversion_failure_is_typed(self):
        class MissingPath:
            calls = 0
            def __fspath__(self):
                self.calls += 1
                raise FileNotFoundError(errno.ENOENT, 'missing', 'private-marker')
        source = MissingPath()
        self.assert_path_free('LIBRARY_SOURCE', lambda: read_source_bytes(source))
        self.assertEqual(source.calls, 1)

    def test_source_failures_name_only_the_file(self):
        plain = self.private / 'plain'
        plain.write_bytes(b'payload')
        for path in (self.private / 'asset.glb', self.private / 'absent' / 'asset.glb',
                     plain / 'asset.glb', self.private / 'null\0.glb'):
            for source in (path, str(path)):
                for operation in (lambda: read_source_bytes(source),
                                  lambda: file_record(source, 'mesh/asset.glb')):
                    with self.subTest(source=path.name):
                        self.assert_path_free('LIBRARY_SOURCE', operation, asset=path.name)
        with self.denied('lstat', 'plain'):
            message = self.assert_path_free('LIBRARY_SOURCE', lambda: read_source_bytes(plain), asset='plain')
        self.assertIn(os.strerror(errno.EACCES), message)
        with self.assertRaises(RigError) as raised:
            read_source_bytes(plain, 1)
        self.assertEqual((raised.exception.report['code'], raised.exception.report['asset']),
                         ('LIBRARY_PAYLOAD', 'plain'))
        self.assert_path_free('LIBRARY_SOURCE', lambda: read_source_bytes(os.fsencode(plain)))

    def test_exclusive_rename_diagnostics_stay_path_free(self):
        import atomic_publish
        windows_native = OSError(errno.EINVAL, 'native error')
        windows_native.winerror = 50
        cases = (
            ('unsupported', OSError(errno.ENOTSUP, atomic_publish._UNSUPPORTED_MESSAGE, str(self.private / 'target')),
             'choose a folder on another drive'),
            ('ambiguous', OSError(errno.ENOTSUP, atomic_publish._AMBIGUOUS_MESSAGE, str(self.private / 'target')),
             'if your system supports exclusive rename'),
            ('enosys', OSError(errno.ENOTSUP, atomic_publish._ENOSYS_MESSAGE, str(self.private / 'target')),
             'unavailable on this system'),
            ('unavailable', OSError(errno.ENOTSUP, atomic_publish._UNAVAILABLE_MESSAGE, str(self.private / 'target')),
             'unavailable on this system'),
            ('windows', atomic_publish._windows_rename_error(windows_native, self.private / 'target'),
             'choose a folder on another drive'),
        )
        for label, failure, expected in cases:
            with self.subTest(operation='create', case=label):
                with patch('asset_library_storage._rename_no_replace', side_effect=failure):
                    message = self.assert_path_free(
                        'LIBRARY_DURABILITY',
                        lambda name=label: AssetLibrary(self.private / f'create-{name}', create=True),
                    )
                self.assertIn(expected, message)
                if label == 'unavailable':
                    self.assertNotIn('drive', message.lower())

        self.fixture.register()
        original = atomic_publish._rename_no_replace
        for label, failure, expected in cases:
            with self.subTest(operation='backup', case=label):
                def fail_backup(stage, destination, *, _failure=failure, **kwargs):
                    if Path(destination).name == f'backup-{label}':
                        raise _failure
                    return original(stage, destination, **kwargs)
                with patch('atomic_publish._rename_no_replace', side_effect=fail_backup):
                    message = self.assert_path_free(
                        'LIBRARY_STORAGE',
                        lambda name=label: self.library.backup(self.private / f'backup-{name}'),
                    )
                self.assertIn(expected, message)
                self.assertFalse((self.private / f'backup-{label}').exists())

        root = self.private / 'library'
        self.library.root.rename(root)
        (root / 'library.sqlite3').unlink()
        for label, failure, expected in cases:
            with self.subTest(operation='rebuild_index', case=label):
                with patch('atomic_publish._rename_no_replace', side_effect=failure):
                    message = self.assert_path_free('LIBRARY_STORAGE', lambda: AssetLibrary.rebuild_index(root))
                self.assertIn(expected, message)

        host_text = OSError(errno.ENOTSUP, f'host detail {self.private}', str(self.private))
        with patch('asset_library_storage._rename_no_replace', side_effect=host_text):
            message = self.assert_path_free('LIBRARY_DURABILITY',
                                            lambda: AssetLibrary(self.private / 'host-text', create=True))
        self.assertNotIn('host detail', message)
        self.assertIn(os.strerror(errno.ENOTSUP), message)

    def test_only_the_checked_diagnostic_is_reported(self):
        import atomic_publish

        class ChangingError(OSError):
            @property
            def strerror(self):
                return next(messages)

        messages = iter((atomic_publish._UNSUPPORTED_MESSAGE, atomic_publish._UNSUPPORTED_MESSAGE,
                         str(self.private)))
        with patch('asset_library_storage._rename_no_replace', side_effect=ChangingError(errno.ENOTSUP, '')):
            message = self.assert_path_free('LIBRARY_DURABILITY',
                                            lambda: AssetLibrary(self.private / 'changing', create=True))
        self.assertIn('choose a folder on another drive', message)

    def test_logical_paths_stay_complete(self):
        reference = self.fixture.register()
        self.assert_path_free('LIBRARY_MISSING', lambda: self.library.read_file(reference, 'mesh/absent.obj'),
                              asset='mesh/absent.obj')

    # Public delivery treats unexpected skips as failures, and Windows accounts
    # may not create symlinks, so define these controls only on POSIX.
    if os.name == 'posix':
        def test_self_referencing_links_are_typed(self):
            loop = self.private / 'loop'
            loop.symlink_to(loop)
            for root in (loop, loop / 'library'):
                for operation in (AssetLibrary, AssetLibrary.rebuild_index):
                    self.assert_path_free('LIBRARY_ROOT', lambda: operation(root))
            self.assert_path_free('LIBRARY_SYMLINK', lambda: read_source_bytes(loop), asset='loop')
            self.assert_path_free('LIBRARY_SOURCE', lambda: read_source_bytes(loop / 'asset.glb'), asset='asset.glb')
            self.assert_path_free('LIBRARY_PATH', lambda: self.library.backup(loop / 'backup'))

        def test_linked_source_folder_is_not_named(self):
            target = self.private / 'target'
            target.mkdir()
            (target / 'asset.glb').write_bytes(b'payload')
            link = self.fixture.root / 'private-marker-link'
            link.symlink_to(target, target_is_directory=True)
            self.assert_path_free('LIBRARY_SYMLINK', lambda: read_source_bytes(link / 'asset.glb'), asset='asset.glb')


class QuotaBreakdownTests(unittest.TestCase):
    """Quota views and admission share the durable record inventory."""

    def setUp(self):
        fixture = foundation_fixture.AssetLibraryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library
        self.root = fixture.root

    def register(self):
        return self.fixture.register()

    def test_duplicate_payloads_and_reachability_are_reported_separately(self):
        first = self.register()
        initial = self.library.storage_status()
        self.assertEqual(initial['payload_bytes'], initial['bytes'])
        self.assertEqual(initial['unreachable_bytes'], 0)
        exact_payloads = {hashlib.sha256(path.read_bytes()).hexdigest(): path.read_bytes()
                          for path in self.fixture.sources.values()}
        with self.library._connect() as db:
            self.library._begin_writer(db)
            self.library.storage.append(
                dict(schema_version=1, kind='version', value=self.fixture.manifest), exact_payloads)
        retried = self.library.storage_status()
        self.assertEqual(retried['payload_bytes'], initial['payload_bytes'])
        self.assertEqual(retried['record_count'], initial['record_count'])
        self.assertEqual(retried['record_bytes'], initial['record_bytes'])

        duplicate_identity = deepcopy(self.fixture.manifest)
        duplicate_identity['identity']['id'] = 'another-triangle'
        second = self.library.register(seal(duplicate_identity), self.fixture.sources)
        self.assertNotEqual(first['id'], second['id'])
        duplicate = self.library.storage_status()
        self.assertEqual(duplicate['payload_bytes'], initial['payload_bytes'])
        self.assertEqual(duplicate['record_count'], initial['record_count'] + 1)
        self.assertGreater(duplicate['record_bytes'], initial['record_bytes'])

        orphan = b'orphan payload for quota accounting'
        digest = hashlib.sha256(orphan).hexdigest()
        self.library.storage._publish(self.library.storage.root / 'blobs', digest, orphan)
        with_orphan = self.library.storage_status()
        self.assertEqual(with_orphan['payload_bytes'], duplicate['payload_bytes'])
        self.assertEqual(with_orphan['unreachable_bytes'], len(orphan))

    def test_annotation_and_event_records_consume_record_quota(self):
        self.register()
        start = self.library.storage_status()
        reference = self.library.list_references()[0]
        self.library.update_annotations(reference, expected_revision=0, tags=['growing'], favorite=False, note='growth')
        annotated = self.library.storage_status()
        self.assertEqual(annotated['record_count'], start['record_count'] + 1)
        self.assertGreater(annotated['record_bytes'], start['record_bytes'])
        event = self.library.append_event('quota', expected_revision=0, document={'kind': 'import'})
        after_event = self.library.storage_status()
        self.assertEqual(event['revision'], 1)
        self.assertEqual(after_event['record_count'], annotated['record_count'] + 1)
        self.assertGreater(after_event['record_bytes'], annotated['record_bytes'])
        self.assertEqual(after_event['payload_bytes'], start['payload_bytes'])

    def test_recovery_at_record_limit_and_refusal_precedes_blob_publication(self):
        import asset_library_storage
        self.register()
        status = self.library.storage_status()
        with patch.object(asset_library_storage, 'MAX_RECORDS', status['record_count']):
            self.library.recover()
            fresh = b'not published when its commit cannot fit'
            digest = hashlib.sha256(fresh).hexdigest()
            record = dict(schema_version=1, kind='test-quota', value={'nonce': 'new'})
            with self.assertRaises(RigError) as raised:
                self.library.storage.append(record, {digest: fresh})
            self.assertEqual(raised.exception.report['code'], 'LIBRARY_DURABILITY')
            self.assertFalse((self.library.storage.root / 'blobs' / digest).exists())


if __name__ == '__main__':
    unittest.main()
