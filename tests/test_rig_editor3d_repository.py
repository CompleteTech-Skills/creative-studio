"""Real native scene persistence, failure recovery and archive regressions."""
from copy import deepcopy
from contextlib import contextmanager, nullcontext
import errno
import hashlib
import io
import struct
import zlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from editor3d_repository import EditorRepository
from rig_errors import RigError, job_lock
from scene3d_example import build_example


class EditorRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'source'
        build_example(self.source)
        self.repo=EditorRepository.create(self.source,self.root/'editor')

    def move(self, x=3):
        return {'schema_version':1,'commands':[{'operation':'transform','parameters':{
            'identifier':'mesh','transform':{'translation':[x,0,0],'rotation':[0,0,0,1],'scale':[1,1,1]}}}]}

    def mesh_x(self, snapshot):
        return next(n for n in snapshot['scene']['nodes'] if n['id']=='mesh')['transform']['translation'][0]

    def test_actual_native_edit_reopens_and_original_payload_survives(self):
        original=(self.source/'triangle.obj').read_bytes();before=self.repo.snapshot()
        result=self.repo.apply(0,self.move(8),'move',expected_sha256=before['sha256'])
        reopened=EditorRepository(self.root/'editor').snapshot()
        self.assertEqual(result,reopened);self.assertEqual(self.mesh_x(reopened),8)
        self.assertEqual(self.repo.read_file('triangle.obj',reopened['sha256']),original)
        self.assertEqual((self.source/'triangle.obj').read_bytes(),original)
        self.assertEqual(self.mesh_x(self.repo.snapshot(0)),2)
        self.assertEqual(result['revision'],1)

    def test_discard_reserves_directory_entries_before_building(self):
        from scene3d_contracts import canonical_bytes

        def stop(*args):
            raise SystemExit

        project_path = self.source / 'project.json'
        project = json.loads(project_path.read_bytes())
        for depth in (36, 35, 34):
            name = 'd/' * depth + 'audit.txt'
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'audit')
            data = deepcopy(project)
            data['provenance']['inputs'].append(dict(path=name, sha256=hashlib.sha256(b'audit').hexdigest()))
            project_path.write_bytes(canonical_bytes(data))
            repo = EditorRepository.create(self.source, self.root / str(depth), limits={'max_files': 13})
            if depth == 35:
                (repo.root / 'journal').rmdir()  # Empty directories disappear on Save As.
            if depth > 34:
                with self.assertRaises(RigError) as refused:
                    repo.transact_native(0, 'stop', {}, stop)
                self.assertEqual(refused.exception.report['code'], 'EDITOR3D_LIMIT')
            else:
                with self.assertRaises(SystemExit):
                    repo.transact_native(0, 'stop', {}, stop)
                repo.discard_incomplete('stop', 0)
                self.assertEqual(len(list(repo.root.rglob('*'))), 52)
            self.assertFalse(repo.recovery())
            repo.archive(self.root / f'{depth}.zip')
            repo.save_as(self.root / f'copy-{depth}')
            path.unlink()

    def test_checkpoint_preserves_pending_discard_entry(self):
        import editor3d_repository as module

        repo = EditorRepository.create(self.source, self.root / 'pending', limits={'max_files': 14})
        for i in range(39):
            (repo.root / f'empty-{i}').mkdir()
        with patch.object(module, '_sync_directory', side_effect=lambda path: (
                sys.exit() if path == repo.root else None)), self.assertRaises(SystemExit):
            repo.transact_native(0, 'stop', {}, self.fail)
        with self.assertRaisesRegex(RigError, 'Checkpoint'):
            repo.checkpoint(0)
        repo.discard_incomplete('stop', 0)
        repo.archive(self.root / 'pending.zip')

    def test_committed_record_chain_rejects_scene_substitution(self):
        first = self.repo.apply(0, self.move(8), 'move')
        path = self.repo.root / 'revisions/00000001/record.json'
        original = path.read_bytes()
        for latest in (1, 2):
            if latest == 2:
                self.repo.apply(1, self.move(9), 'later')
            self.assertFalse(self.repo.recovery())
            path.write_text(json.dumps(dict(json.loads(original), scene_path='example-scene.json')))
            for operation in (lambda: EditorRepository(self.repo.root), self.repo.snapshot, self.repo.history,
                              lambda: self.repo.native_snapshot(1, first['sha256']),
                              lambda: self.repo.read_file('triangle.obj', first['sha256']),
                              lambda: self.repo.apply(0, self.move(8), 'move'),
                              lambda: self.repo.archive(self.root / 'changed.zip')):
                with self.subTest(latest=latest, operation=operation):
                    with self.assertRaises(RigError) as refused:
                        operation()
                    self.assertEqual(refused.exception.report['code'], 'EDITOR3D_HASH')
            path.write_bytes(original)
            self.assertEqual(self.mesh_x(self.repo.snapshot(1)), 8)

    def test_archive_rejects_changed_prior_record_with_matching_member_receipt(self):
        self.repo.apply(0, self.move(), 'edit')
        archive = self.root / 'project.zip'
        self.repo.archive(archive)
        with zipfile.ZipFile(archive) as source:
            members = {name: source.read(name) for name in source.namelist()}
        name = 'revisions/00000000/record.json'
        payload = json.dumps(dict(json.loads(members[name]), label='Changed import')).encode()
        members[name] = payload
        receipt = json.loads(members['archive-receipt.json'])
        receipt['files'][name] = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        members['archive-receipt.json'] = json.dumps(receipt).encode()
        changed = io.BytesIO()
        with zipfile.ZipFile(changed, 'w') as output:
            for name, data in members.items():
                output.writestr(name, data)
        with self.assertRaisesRegex(RigError, 'parent digest'):
            self.repo.verify_archive(changed)

    def test_create_accounts_for_repository_metadata_before_publication(self):
        from scene3d_contracts import load_project

        bundle = load_project(self.source)
        for limits in ({'max_files': len(bundle['inventory'])}, {'max_bytes': bundle['bytes']}):
            with self.subTest(limits=limits):
                destination = self.root / 'over-budget'
                with self.assertRaises(RigError) as caught:
                    EditorRepository.create(self.source, destination, limits=limits)
                self.assertEqual(caught.exception.report['code'], 'EDITOR3D_LIMIT')
                self.assertFalse(destination.exists())
        self.assertEqual(load_project(self.source)['inventory'], bundle['inventory'])

    def test_metadata_read_limit_is_checked_before_create_or_edit_publication(self):
        import editor3d_repository as module

        revision_record = self.repo.root / 'revisions' / '00000000' / 'record.json'
        before = self.repo.snapshot()
        limit = revision_record.stat().st_size
        destination = self.root / 'oversized-record'
        with patch.object(module, 'MAX_METADATA_BYTES', limit - 1):
            with self.assertRaises(RigError) as created:
                EditorRepository.create(self.source, destination)
        self.assertEqual(created.exception.report['code'], 'EDITOR3D_LIMIT')
        self.assertFalse(destination.exists())
        with patch.object(module, 'MAX_METADATA_BYTES', limit):
            with self.assertRaises(RigError) as edited:
                self.repo.apply(0, self.move(8), 'oversized-record')
        self.assertEqual(edited.exception.report['code'], 'EDITOR3D_LIMIT')
        self.assertEqual(self.repo.snapshot(), before)
        self.assertFalse(self.repo.recovery())

    @unittest.skipUnless(os.name == 'posix', 'Native directory synchronization is POSIX-specific.')
    def test_native_directories_are_synced_before_revision_is_verified(self):
        import editor3d_repository as module

        events = []
        sync_directory = module._sync_directory
        write_metadata = module._write_metadata

        def sync(path):
            events.append(('sync', Path(path)))
            return sync_directory(path)

        def write(path, value):
            if path.parent.name == 'journal' and value.get('status') == 'verified':
                events.append(('verified', path))
            if path == self.repo.root / 'HEAD.json':
                events.append(('head', path))
            return write_metadata(path, value)

        with patch.object(module, '_sync_directory', side_effect=sync), \
             patch.object(module, '_write_metadata', side_effect=write):
            saved = self.repo.apply(0, self.move(8), 'sync-native')
        verified = next(index for index, (event, _) in enumerate(events) if event == 'verified')
        stages = [path for _, path in events[:verified] if path.name == 'native']
        self.assertEqual(len(stages), 1)
        nested = stages[0] / 'versions' / 'example-scene'
        self.assertIn(('sync', nested), events[:verified])
        self.assertLess(events.index(('sync', nested)), events.index(('sync', stages[0])))
        self.assertLess(events.index(('sync', stages[0])),
                        events.index(('sync', stages[0].parent.parent)))
        self.assertLess(events.index(('sync', stages[0].parent.parent)), verified)
        head = events.index(('head', self.repo.root / 'HEAD.json'))
        self.assertIn(('sync', self.repo.root / 'journal'), events[head + 1:])
        self.assertEqual(EditorRepository(self.repo.root).snapshot()['sha256'], saved['sha256'])

    def test_apply_rejects_source_project_replaced_after_revision_validation(self):
        import editor3d_repository as module
        import scene3d_snapshot
        from scene3d_contracts import canonical_bytes, load_project
        for phase in ('before-working-load', 'before-snapshot-load'):
            with self.subTest(phase=phase):
                self.repo = EditorRepository.create(self.source, self.root/('editor-'+phase))
                before = self.repo.snapshot()
                head_bytes = (self.repo.root/'HEAD.json').read_bytes()
                project_path = self.repo.root/'revisions/00000000/native/project.json'
                original = project_path.read_bytes()
                foreign = json.loads(original)
                foreign['name'] = 'A valid but unadmitted project revision'
                replacement = canonical_bytes(foreign)
                observed = []
                def replace_source():
                    project_path.write_bytes(replacement)
                    # This remains a valid native project; rejection must bind
                    # the originally admitted revision, not merely its schema.
                    load_project(project_path.parent)
                    observed.append(phase)
                real_load = module.load_project
                real_snapshot = scene3d_snapshot.snapshot_project
                calls = []
                def load(source):
                    calls.append(source)
                    if phase == 'before-working-load' and len(calls) == 2:
                        replace_source()
                    return real_load(source)
                def snapshot(*args, **kwargs):
                    if phase == 'before-snapshot-load':
                        replace_source()
                    return real_snapshot(*args, **kwargs)
                try:
                    with patch.object(module, 'load_project', side_effect=load), \
                         patch.object(scene3d_snapshot, 'snapshot_project', side_effect=snapshot):
                        with self.assertRaises(RigError) as caught:
                            self.repo.apply(0, self.move(8), 'changed-project-'+phase)
                    self.assertEqual(caught.exception.report['code'], 'SCENE3D_SOURCE_CHANGED')
                    self.assertEqual(observed, [phase])
                    self.assertEqual(project_path.read_bytes(), replacement)
                    self.assertEqual((self.repo.root/'HEAD.json').read_bytes(), head_bytes)
                    self.assertFalse(self.repo.recovery())
                    self.assertEqual(sorted(p.name for p in (self.repo.root/'revisions').iterdir()), ['00000000'])
                finally:
                    project_path.write_bytes(original)
                self.assertEqual(EditorRepository(self.repo.root).snapshot(), before)

    def test_compound_failure_keeps_head_and_native_source_unchanged(self):
        before=self.repo.snapshot();batch=self.move(9)
        batch['commands'].append({'operation':'reparent','parameters':{'identifier':'root','parent':'mesh'}})
        with self.assertRaises(RigError):self.repo.apply(0,batch,'cycle')
        self.assertEqual(self.repo.snapshot(),before)
        self.assertFalse(self.repo.recovery())
        self.assertEqual(len(self.repo.history()),1)

    def test_expected_revision_and_hash_reject_stale_writer(self):
        stale=EditorRepository(self.root/'editor');before=stale.snapshot()
        self.repo.apply(0,self.move(),'first')
        for revision,digest in ((0,before['sha256']),(1,'0'*64)):
            with self.subTest(revision=revision),self.assertRaises(RigError) as caught:
                stale.apply(revision,self.move(7),'stale-'+str(revision),expected_sha256=digest)
            self.assertEqual(caught.exception.report['code'],'EDITOR3D_STALE')
        self.assertEqual(self.repo.snapshot()['revision'],1)

    def test_invalid_installed_native_data_does_not_advance_head(self):
        import editor3d_repository as module
        before = self.repo.snapshot()
        head_bytes = (self.repo.root/'HEAD.json').read_bytes()
        real_write = module._write_metadata
        observed = []
        def write(path, value):
            result = real_write(path, value)
            if path.parent.name == 'journal' and value.get('status') == 'published':
                observed.append(value['revision'])
                native = self.repo.root/f"revisions/{value['revision']:08d}/native/triangle.obj"
                native.write_bytes(b'not the verified native resource')
            return result
        with patch.object(module, '_write_metadata', side_effect=write):
            with self.assertRaises(RigError) as caught:
                self.repo.apply(0, self.move(8), 'invalid-installed-native')
        self.assertEqual(observed, [1])
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_HASH')
        self.assertEqual((self.repo.root/'HEAD.json').read_bytes(), head_bytes)
        self.assertEqual(EditorRepository(self.repo.root).snapshot(), before)
        journals = list((self.repo.root/'journal').glob('*.json'))
        self.assertEqual(len(journals), 1)
        self.assertEqual(json.loads(journals[0].read_bytes())['status'], 'published')

    def test_installed_record_must_match_the_verified_transaction(self):
        import editor3d_repository as module
        before = self.repo.snapshot()
        head_bytes = (self.repo.root/'HEAD.json').read_bytes()
        real_write = module._write_metadata
        observed = []
        def write(path, value):
            result = real_write(path, value)
            if path.parent.name == 'journal' and value.get('status') == 'published':
                observed.append(value['revision'])
                record_path = self.repo.root/f"revisions/{value['revision']:08d}/record.json"
                record = json.loads(record_path.read_bytes())
                record['transaction_id'] = 'different-valid-transaction'
                real_write(record_path, record)
            return result
        with patch.object(module, '_write_metadata', side_effect=write):
            with self.assertRaises(RigError) as caught:
                self.repo.apply(0, self.move(8), 'installed-record-binding')
        self.assertEqual(observed, [1])
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_HASH')
        self.assertEqual((self.repo.root/'HEAD.json').read_bytes(), head_bytes)
        self.assertEqual(EditorRepository(self.repo.root).snapshot(), before)
        self.assertEqual(len(list((self.repo.root/'journal').glob('*.json'))), 1)

    def test_idempotent_delivery_does_not_duplicate_undo_history(self):
        first=self.repo.apply(0,self.move(),'same');self.repo.apply(1,self.move(4),'second')
        self.assertEqual(self.repo.apply(0,self.move(),'same'),first)
        self.assertEqual(len(self.repo.history()),3)
        with self.assertRaises(RigError):self.repo.apply(2,self.move(7),'same')

    def test_os_lock_serializes_process_writers(self):
        script='''from editor3d_repository import EditorRepository
from rig_errors import RigError
import sys
r=EditorRepository(sys.argv[1])
try:r.restore_revision(0,0,'concurrent')
except RigError as e:
 print(e.report['code']);sys.exit(0)
raise AssertionError('writer was not excluded')
'''
        with job_lock(self.repo.root):
            result=subprocess.run([sys.executable,'-c',script,str(self.repo.root)],
                env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'scripts')},capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('RIG_BUSY',result.stdout)
        self.assertEqual(self.repo.snapshot()['revision'],0)

    def test_undo_redo_and_divergent_edit_have_durable_separate_revisions(self):
        self.repo.apply(0,self.move(9),'a')
        self.assertEqual(self.mesh_x(self.repo.undo(1,'undo-a')),2)
        self.assertEqual(self.mesh_x(self.repo.redo(2,'redo-a')),9)
        self.repo.undo(3,'undo-b')
        self.repo.apply(4,self.move(6),'divergent')
        with self.assertRaises(RigError):self.repo.redo(5,'redo-invalid')
        self.assertEqual(self.mesh_x(EditorRepository(self.repo.root).snapshot()),6)
        self.assertEqual(len(self.repo.history()),6)

    def test_begin_drag_keeps_verified_base_across_intervening_save(self):
        base = self.repo.snapshot()
        other = EditorRepository(self.repo.root)
        read_head = self.repo._head

        def read_then_save(**kwargs):
            head = read_head(**kwargs)
            if head['revision'] == 0:
                other.apply(0, self.move(5), 'other')
            return head

        with patch.object(self.repo, '_head', side_effect=read_then_save):
            started = self.repo.begin_drag(0, expected_sha256=base['sha256'])
        self.assertEqual(started, base)
        preview = self.repo.preview_drag(self.move(7))
        self.assertEqual((preview['revision'], preview['sha256']), (started['revision'], started['sha256']))
        current = self.repo.cancel_drag()
        self.assertEqual(current['revision'], 1)
        for revision, digest in ((0, current['sha256']), (1, base['sha256'])):
            with self.assertRaises(RigError) as stale:
                self.repo.begin_drag(revision, expected_sha256=digest)
            self.assertEqual(stale.exception.report['code'], 'EDITOR3D_STALE')

    def test_failed_drag_snapshot_does_not_block_autosave_or_retry(self):
        self.repo.request_autosave()
        with patch.object(self.repo, '_bundle', side_effect=OSError('read failed')):
            with self.assertRaises(RigError) as failed:
                self.repo.begin_drag(0)
        self.assertEqual(failed.exception.report['code'], 'EDITOR3D_FILE')
        self.assertTrue(self.repo.autosave(force=True)['saved'])
        self.assertEqual(self.repo.begin_drag(0)['revision'], 0)
        self.repo.cancel_drag()

    def test_drag_preview_cancel_and_single_commit(self):
        before=(self.repo.root/'HEAD.json').read_bytes()
        self.repo.begin_drag(0)
        for x in range(3,13):self.assertEqual(self.mesh_x(self.repo.preview_drag(self.move(x))),x)
        self.assertEqual((self.repo.root/'HEAD.json').read_bytes(),before)
        self.repo.cancel_drag();self.assertEqual(self.mesh_x(self.repo.snapshot()),2)
        self.repo.begin_drag(0);self.repo.preview_drag(self.move(20))
        committed=self.repo.commit_drag('drag')
        self.assertEqual(committed['revision'],1);self.assertEqual(len(self.repo.history()),2)

    def test_stale_drag_commit_preserves_preview_for_retry_or_cancel(self):
        self.repo.begin_drag(0);self.repo.preview_drag(self.move(20))
        other=EditorRepository(self.repo.root);other.apply(0,self.move(5),'other')
        with self.assertRaises(RigError):self.repo.commit_drag('stale-drag')
        self.assertEqual(self.mesh_x(self.repo.cancel_drag()),5)

    def test_debounced_autosave_does_not_commit_incomplete_drag_or_erase_undo(self):
        self.repo.apply(0,self.move(),'change');self.repo.request_autosave(now=10)
        self.assertFalse(self.repo.autosave(now=10.5)['saved'])
        self.repo.begin_drag(1);self.repo.preview_drag(self.move(50))
        self.assertFalse(self.repo.autosave(now=20,force=True)['saved'])
        self.repo.cancel_drag();saved=self.repo.autosave(now=20)
        self.assertTrue(saved['saved']);self.assertEqual(saved['revision'],1)
        self.assertEqual(self.mesh_x(self.repo.undo(1,'undo')),2)
        self.assertEqual(json.loads((self.repo.root/'autosave.json').read_text())['revision'],1)

    def test_auto_checkpoint_schedules_new_commits_and_history_only(self):
        first = self.repo.apply(0, self.move(), 'move', schedule_autosave=True)
        undo = self.repo.undo(1, 'undo', schedule_autosave=True)
        self.assertEqual(self.repo.autosave(force=True)['sha256'], undo['sha256'])
        redo = self.repo.redo(2, 'redo', schedule_autosave=True)
        saved = self.repo.autosave(force=True)
        self.assertEqual((saved['revision'], saved['sha256']), (3, redo['sha256']))

        self.assertEqual(self.repo.apply(0, self.move(), 'move', schedule_autosave=True)['sha256'], first['sha256'])
        with self.assertRaises(RigError):
            self.repo.apply(2, self.move(5), 'stale', schedule_autosave=True)
        self.assertEqual(self.repo.autosave(force=True)['reason'], 'no-pending-change')

    def test_failed_checkpoint_retries_and_superseded_checkpoint_is_skipped(self):
        scheduled = self.repo.apply(0, self.move(), 'move', schedule_autosave=True)
        import editor3d_repository as module
        if module.private_stage_fd_supported():
            self.enterContext(patch.object(module, 'private_stage_supported', return_value=False))
        failure = OSError('checkpoint unavailable')
        with patch.object(module, '_write_metadata', side_effect=failure), patch.object(
                module, '_write_checkpoint_at', side_effect=failure) as descriptor:
            with self.assertRaises(RigError) as caught:
                self.repo.autosave(force=True)
            self.assertIs(caught.exception.__cause__, failure)
            if module.private_stage_fd_supported():
                descriptor.assert_called_once()
        checkpoint = self.repo.root / 'autosave.json'
        self.assertFalse(checkpoint.exists())
        self.assertEqual(self.repo.autosave(force=True)['sha256'], scheduled['sha256'])
        checkpoint_bytes = checkpoint.read_bytes()

        self.repo.apply(1, self.move(4), 'next', schedule_autosave=True)
        EditorRepository(self.repo.root).apply(2, self.move(5), 'separate-writer')
        self.assertEqual(self.repo.autosave(force=True)['reason'], 'superseded')
        self.assertEqual(checkpoint.read_bytes(), checkpoint_bytes)

    def test_manual_autosave_request_and_non_due_poll_do_not_take_writer_lock(self):
        with job_lock(self.repo.root):
            self.repo.request_autosave(now=10)
            self.assertEqual(self.repo.autosave(now=10.5)['reason'], 'debounced')
        self.assertTrue(self.repo.autosave(now=20)['saved'])

    def test_autosave_refuses_portable_slot_alias_and_edits_remain_writable(self):
        self.repo.apply(0, self.move(), 'first', schedule_autosave=True)
        alias = self.repo.root / 'AUTOSAVE.JSON'
        alias.write_bytes(b'separate file')
        with self.assertRaises(RigError) as caught:
            self.repo.autosave(force=True)
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')
        self.assertEqual(alias.read_bytes(), b'separate file')
        self.assertNotIn('autosave.json', {entry.name for entry in self.repo.root.iterdir()})
        second = self.repo.apply(1, self.move(4), 'second', schedule_autosave=True)
        self.assertEqual(self.mesh_x(EditorRepository(self.repo.root).snapshot()), 4)
        alias.unlink()
        self.assertEqual(self.repo.autosave(force=True)['sha256'], second['sha256'])

    def test_autosave_preserves_nonregular_exact_slot(self):
        checkpoint = self.repo.root / 'autosave.json'
        checkpoint.mkdir()
        self.repo.request_autosave()
        with self.assertRaises(RigError) as caught:
            self.repo.autosave(force=True)
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')
        self.assertTrue(checkpoint.is_dir())
        checkpoint.rmdir()
        self.assertTrue(self.repo.autosave(force=True)['saved'])

    def test_autosave_rechecks_root_identity_after_verification(self):
        from editor3d_repository import _directory_identity

        verified = False
        bundle = self.repo._bundle

        def mark_verified(record):
            nonlocal verified
            result = bundle(record)
            verified = True
            return result

        def identity(path):
            device, inode = _directory_identity(path)
            return device, inode + int(verified)

        self.repo.request_autosave()
        with patch.object(self.repo, '_bundle', side_effect=mark_verified), patch(
                'editor3d_repository._directory_identity', side_effect=identity):
            with self.assertRaises(RigError) as caught:
                self.repo.autosave(force=True)
        self.assertTrue(verified)
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')
        self.assertFalse((self.repo.root / 'autosave.json').exists())
        self.assertTrue(self.repo.autosave(force=True)['saved'])

    def test_autosave_descriptor_publication_can_replace_its_own_checkpoint(self):
        from atomic_publish import private_stage_fd_supported

        if not (private_stage_fd_supported() and os.scandir in os.supports_fd and os.rename in os.supports_dir_fd):
            self.skipTest('Descriptor-relative publication is unavailable.')
        with patch('editor3d_repository.private_stage_supported', return_value=False):
            self.repo.request_autosave()
            self.assertEqual(self.repo.autosave(force=True)['revision'], 0)
            expected = self.repo.apply(0, self.move(4), 'descriptor-checkpoint', schedule_autosave=True)
            self.assertTrue(self.repo.autosave(force=True)['saved'])
        stored = json.loads((self.repo.root / 'autosave.json').read_bytes())
        self.assertEqual((stored['revision'], stored['sha256']), (expected['revision'], expected['sha256']))
        self.assertFalse(list(self.repo.root.glob('.autosave-*.tmp')))

    def test_checkpoint_and_restore_are_conflict_checked(self):
        self.repo.apply(0,self.move(),'move');checkpoint=self.repo.checkpoint(1)
        self.assertEqual(checkpoint['sha256'],self.repo.snapshot()['sha256'])
        with self.assertRaises(RigError):self.repo.checkpoint(0)
        restored=self.repo.restore_revision(0,1,'restore')
        self.assertEqual(restored['revision'],2);self.assertEqual(self.mesh_x(restored),2)

    def test_checkpoint_admission_preserves_archive_and_allows_exact_replacement(self):
        def save(repository, name):
            if name == 'autosave':
                repository.request_autosave()
                return repository.autosave(force=True)
            return repository.checkpoint(0)

        baseline = len(self.repo._all_files())
        for name in ('checkpoint', 'autosave'):
            for budget in ('files', 'bytes'):
                with self.subTest(name=name, budget=budget):
                    label = name + '-' + budget
                    limits = {'max_files': baseline} if budget == 'files' else {'max_bytes': 100_000}
                    repository = EditorRepository.create(self.source, self.root / label, limits=limits)
                    if budget == 'bytes':
                        used = sum(item['bytes'] for item in repository._all_files().values())
                        (repository.root / 'padding.bin').write_bytes(bytes(limits['max_bytes'] - used))
                    original = repository._all_files()
                    with self.assertRaises(RigError) as refused:
                        save(repository, name)
                    self.assertEqual(refused.exception.report['code'], 'EDITOR3D_LIMIT')
                    self.assertEqual(repository._all_files(), original)
                    archive = self.root / (label + '.zip')
                    repository.archive(archive)
                    self.assertEqual(EditorRepository.verify_archive(archive)['files'], original)
            repository = EditorRepository.create(self.source, self.root / (name + '-replace'),
                                                 limits={'max_files': baseline + 2, 'max_bytes': 100_000})
            save(repository, name)
            used = sum(item['bytes'] for item in repository._all_files().values())
            (repository.root / 'padding.bin').write_bytes(bytes(repository.limits['max_bytes'] - used))
            self.assertEqual(save(repository, name)['revision'], 0)
            stored = (repository.root / (name + '.json')).read_bytes()
            # A growing replacement must leave its predecessor intact.
            (repository.root / (name + '.json')).write_bytes(stored[:-1])
            with (repository.root / 'padding.bin').open('ab') as padding:
                padding.write(b'x')
            with self.assertRaises(RigError) as refused:
                save(repository, name)
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_LIMIT')
            self.assertEqual((repository.root / (name + '.json')).read_bytes(), stored[:-1])

    def test_history_rejects_changed_staged_inventory_and_preserves_head(self):
        import editor3d_repository as module
        from scene3d_contracts import canonical_bytes

        def changed_copy(source, destination, limits):
            result = original_copy(source, destination, limits)
            project = dict(result['project'], name='Different valid native project')
            (destination / 'project.json').write_bytes(canonical_bytes(project))
            return result

        original_copy = module._copy_closure
        moved = self.repo.apply(0, self.move(4), 'move')
        for action in ('restore', 'undo', 'redo'):
            with self.subTest(action=action):
                if action == 'redo':
                    self.repo.undo(moved['revision'], 'prepare-redo')
                before = self.repo.snapshot()
                revision = before['revision']
                with patch.object(module, '_copy_closure', side_effect=changed_copy):
                    with self.assertRaises(RigError) as changed:
                        if action == 'restore':
                            self.repo.restore_revision(0, revision, 'restore')
                        else:
                            getattr(self.repo, action)(revision, 'changed-' + action)
                self.assertEqual(changed.exception.report['code'], 'EDITOR3D_HASH')
                self.assertEqual(self.repo.snapshot(), before)
                self.assertFalse(self.repo.recovery())
                self.assertFalse((self.repo.root / 'revisions' / f'{revision + 1:08d}').exists())

    def fail_head_once(self, write_then_fail=False):
        import editor3d_repository as module
        real=module._write_metadata
        def fail(path,value):
            if path.name=='HEAD.json':
                if write_then_fail:real(path,value)
                raise OSError('injected interruption before acknowledgement')
            return real(path,value)
        return patch.object(module,'_write_metadata',side_effect=fail)

    def test_published_but_unacknowledged_revision_recovers_after_reopen(self):
        with self.fail_head_once(),self.assertRaises(RigError):self.repo.apply(0,self.move(8),'interrupted')
        reopened=EditorRepository(self.repo.root)
        self.assertEqual(reopened.snapshot()['revision'],0)
        self.assertTrue(reopened.recovery()[0]['can_recover'])
        self.assertEqual(self.mesh_x(reopened.recover('interrupted',0)),8)
        self.assertFalse(reopened.recovery())

    def test_interruption_after_head_commit_is_idempotently_reconciled(self):
        with self.fail_head_once(write_then_fail=True),self.assertRaises(RigError):self.repo.apply(0,self.move(8),'after-head')
        reopened=EditorRepository(self.repo.root);self.assertEqual(reopened.snapshot()['revision'],1)
        self.assertTrue(reopened.recovery()[0]['committed'])
        reopened.recover('after-head',1)
        self.assertFalse(reopened.recovery());self.assertEqual(len(reopened.history()),2)

    def test_corrupt_recovery_head_never_replaces_last_good_head(self):
        with self.fail_head_once(),self.assertRaises(RigError):self.repo.apply(0,self.move(),'corrupt-journal')
        path=next((self.repo.root/'journal').glob('*.json'));value=json.loads(path.read_text())
        value['new_head']['undo']=['bad'];path.write_text(json.dumps(value))
        head=(self.repo.root/'HEAD.json').read_bytes()
        with self.assertRaises(RigError):self.repo.recover('corrupt-journal',0)
        self.assertEqual((self.repo.root/'HEAD.json').read_bytes(),head)

    def test_recovery_requires_exact_bounded_history_before_or_after_head_commit(self):
        import editor3d_repository as module

        for committed in (False, True):
            with self.subTest(committed=committed):
                repo = EditorRepository.create(self.source, self.root / f'bounded-{committed}', limits={'max_history': 2})
                for i in range(3):
                    repo.apply(i, self.move(4 + i), f'edit-{i}')
                with self.fail_head_once(write_then_fail=committed), self.assertRaises(RigError):
                    repo.undo(3, 'recover-undo')
                journal, = (repo.root / 'journal').glob('*.json')
                original = json.loads(journal.read_bytes())
                self.assertEqual(original['new_head']['undo'], [1])
                self.assertEqual(original['new_head']['redo'], [3])
                for key, invalid in [('undo', [0]), ('redo', [2])]:
                    changed = deepcopy(original)
                    changed['new_head'][key] = invalid
                    module._write_metadata(journal, changed)
                    if committed:
                        module._write_metadata(repo.root / 'HEAD.json', changed['new_head'])
                    head = (repo.root / 'HEAD.json').read_bytes()
                    self.assertFalse(repo.recovery()[0]['can_recover'])
                    with self.assertRaises(RigError) as refused:
                        repo.recover('recover-undo', 4 if committed else 3)
                    self.assertEqual(refused.exception.report['code'], 'EDITOR3D_HISTORY')
                    self.assertEqual((repo.root / 'HEAD.json').read_bytes(), head)
                    self.assertTrue(journal.is_file())
                module._write_metadata(journal, original)
                if committed:
                    module._write_metadata(repo.root / 'HEAD.json', original['new_head'])
                recovered = repo.recover('recover-undo', 4 if committed else 3)
                self.assertEqual(self.mesh_x(recovered), 5)
                self.assertEqual(self.mesh_x(repo.redo(4, 'redo')), 6)

    def test_public_snapshots_only_admit_committed_revisions(self):
        with self.fail_head_once(), self.assertRaises(RigError):
            self.repo.apply(0, self.move(8), 'pending')
        reopened = EditorRepository(self.repo.root)
        item, = reopened.recovery()
        revision, digest = item['revision'], item['new_head']['sha256']
        for select, args in ((reopened.snapshot, (revision,)), (reopened.native_snapshot, (revision, digest))):
            with self.assertRaises(RigError) as refused:
                select(*args)
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_REVISION')
        self.assertEqual(reopened.history()[-1]['revision'], 0)
        recovered = reopened.recover('pending', 0)
        self.assertEqual(reopened.snapshot(revision), recovered)
        self.assertEqual(reopened.native_snapshot(revision, digest)['inventory'], recovered['inventory'])

    def test_recovery_acknowledges_exact_revision_after_next_writer_commits(self):
        import editor3d_repository as module

        with self.fail_head_once(), self.assertRaises(RigError):
            self.repo.apply(0, self.move(8), 'pending')
        next_writer = EditorRepository(self.repo.root)
        waiting = [True]

        @contextmanager
        def advance_on_unlock(root):
            with job_lock(root):
                yield
            if waiting:
                waiting.pop()
                next_writer.undo(1, 'downstream')

        with patch.object(module, 'job_lock', advance_on_unlock):
            recovered = self.repo.recover('pending', 0)
        self.assertEqual(self.repo.snapshot()['revision'], 2)
        self.assertEqual(recovered, self.repo.snapshot(1))
        self.assertEqual(self.mesh_x(recovered), 8)
        self.assertTrue(recovered['undo_available'])
        self.assertFalse(recovered['redo_available'])

    def test_verified_private_stage_can_recover_before_publication(self):
        import editor3d_repository as module
        with patch.object(module,'_rename_no_replace',side_effect=OSError('injected publication stop')):
            with self.assertRaises(RigError):self.repo.apply(0,self.move(8),'before-publish')
        self.assertEqual(self.repo.snapshot()['revision'],0)
        self.assertTrue(self.repo.recovery()[0]['can_recover'])
        self.assertEqual(self.mesh_x(self.repo.recover('before-publish',0)),8)

    def test_verified_journal_recovers_an_already_installed_revision(self):
        import editor3d_repository as module
        write_metadata = module._write_metadata

        def stop_after_install(path, value):
            if path.parent.name == 'journal' and value['status'] == 'published':
                raise OSError('injected interruption after install')
            write_metadata(path, value)

        before = self.repo.snapshot()
        source_bytes = (self.source / 'triangle.obj').read_bytes()
        with patch.object(module, '_write_metadata', side_effect=stop_after_install):
            with self.assertRaises(RigError):
                self.repo.apply(0, self.move(8), 'after-install')

        reopened = EditorRepository(self.repo.root)
        item, = reopened.recovery()
        self.assertEqual(item['status'], 'verified')
        self.assertTrue(item['can_recover'])
        self.assertEqual(reopened.snapshot(), before)
        journal, = (reopened.root / 'journal').glob('*.json')
        original = journal.read_bytes()
        with self.assertRaisesRegex(RigError, 'Only an unverified'):
            reopened.discard_incomplete('after-install', 0)
        # A stale building journal must not strand the installed revision.
        module._write_metadata(journal, dict(json.loads(original), status='building', new_head=None, record_sha256=None))
        with self.assertRaisesRegex(RigError, 'installed revision'):
            reopened.discard_incomplete('after-install', 0)
        self.assertTrue(journal.exists())
        journal.write_bytes(original)
        recovered = reopened.recover('after-install', 0, expected_sha256=before['sha256'])
        self.assertEqual(self.mesh_x(recovered), 8)
        self.assertEqual(EditorRepository(self.repo.root).snapshot(), recovered)
        self.assertFalse(reopened.recovery())
        self.assertEqual(reopened.read_file('triangle.obj', before['sha256']), source_bytes)
        self.assertEqual((self.source / 'triangle.obj').read_bytes(), source_bytes)

    def test_mutation_rejects_live_head_stacks_that_disagree_with_committed_records(self):
        self.repo.apply(0, self.move(4), 'first-move')
        current = self.repo.apply(1, self.move(9), 'second-move')
        head_path = self.repo.root / 'HEAD.json'
        original = head_path.read_bytes()
        head = json.loads(original)
        self.assertEqual(head['undo'], [0, 1])
        head['undo'] = [0]
        changed = json.dumps(head).encode('utf-8')
        head_path.write_bytes(changed)

        reopened = EditorRepository(self.repo.root)
        for action in (
                lambda: reopened.undo(2, 'wrong-undo', expected_sha256=current['sha256']),
                lambda: reopened.apply(2, self.move(12), 'wrong-apply', expected_sha256=current['sha256']),
                reopened.snapshot):
            with self.assertRaises(RigError) as refused:
                action()
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_HISTORY')
        self.assertEqual(head_path.read_bytes(), changed)
        self.assertFalse((self.repo.root / 'revisions/00000003').exists())
        self.assertFalse(reopened.recovery())
        head_path.write_bytes(original)
        self.assertEqual(self.mesh_x(reopened.undo(2, 'correct-undo')), 4)

    def test_discard_releases_stage_after_actual_oversized_partial_import_exit(self):
        small = EditorRepository.create(self.source, self.root / 'bounded-editor',
                                        limits={'max_file_bytes': 32768})
        before = small.snapshot()
        native = (self.source / 'triangle.obj').read_bytes()
        child = """import os
import sys
from editor3d_repository import EditorRepository
repo = EditorRepository(sys.argv[1])
def unverified(source, destination, scene):
    destination.mkdir()
    (destination / 'partial.obj').write_bytes(b'x' * 32769)
    os._exit(47)
repo.transact_native(0, 'oversized-interruption', {}, unverified)
"""
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
        exited = subprocess.run([sys.executable, '-B', '-c', child, str(small.root)],
                                env=env, capture_output=True, timeout=20)
        self.assertEqual(exited.returncode, 47)
        reopened = EditorRepository(small.root)
        item, = reopened.recovery()
        self.assertEqual((item['status'], item['can_recover']), ('building', False))
        self.assertEqual(reopened.snapshot(), before)
        reopened.discard_incomplete('oversized-interruption', 0, expected_sha256=before['sha256'])
        self.assertFalse((small.root / 'revisions' / item['stage']).exists())
        self.assertFalse(reopened.recovery())
        self.assertEqual(len(list((small.root / 'failed').glob('*.json'))), 1)
        self.assertEqual(self.mesh_x(reopened.apply(0, self.move(8), 'after-discard')), 8)
        self.assertEqual((self.source / 'triangle.obj').read_bytes(), native)

    def test_archive_refuses_captured_payload_that_differs_from_immutable_revision(self):
        original = self.repo.root / 'revisions/00000000/native/triangle.obj'
        saved_bytes = original.read_bytes()
        capture_files = self.repo._all_files
        archive = self.root / 'drift.zip'

        def drift_during_capture():
            original.write_bytes(saved_bytes + b'\n')
            return capture_files()

        try:
            with patch.object(self.repo, '_all_files', side_effect=drift_during_capture):
                with self.assertRaises(RigError) as refused:
                    self.repo.archive(archive)
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_ARCHIVE')
            self.assertIn('Archived revision file differs from its immutable inventory.',
                          refused.exception.report['message'])
            self.assertFalse(archive.exists())
        finally:
            original.write_bytes(saved_bytes)
        self.repo.archive(archive)
        restored = EditorRepository.restore_archive(archive, self.root / 'drift-control')
        self.assertEqual(restored.snapshot(), self.repo.snapshot())

    def test_read_file_is_bound_to_snapshot_inventory(self):
        view=self.repo.snapshot()
        for path in ('../secret','HEAD.json','unknown.obj'):
            with self.subTest(path=path),self.assertRaises(RigError):self.repo.read_file(path,view['sha256'])
        with self.assertRaises(RigError):self.repo.read_file('triangle.obj','0'*64)
        native=self.repo.root/'revisions/00000000/native/triangle.obj';native.write_bytes(b'corrupt')
        with self.assertRaises(RigError):self.repo.read_file('triangle.obj',view['sha256'])
        with self.assertRaises(RigError):self.repo.snapshot()

    def test_publishers_check_and_reuse_the_actual_sibling_lock(self):
        archive = self.root / 'source.zip'
        self.repo.archive(archive)
        for name, publish in (
                ('create', lambda path: EditorRepository.create(self.source, path)),
                ('copy', self.repo.save_as),
                ('restore', lambda path: EditorRepository.restore_archive(archive, path))):
            with self.subTest(operation=name):
                destination = self.root / name / 'scene'
                lock = destination.with_name('.scene.rig.lock')
                lock.mkdir(parents=True)
                marker = lock / 'keep'
                marker.write_bytes(b'foreign')
                with self.assertRaises(RigError) as refused:
                    publish(destination)
                self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
                self.assertFalse(destination.exists())
                self.assertEqual(marker.read_bytes(), b'foreign')
                marker.unlink()
                lock.rmdir()

                lock.write_bytes(b'existing lock')
                original = lock.stat()
                published = publish(destination)
                self.assertEqual(published.checkpoint(0)['revision'], 0)
                self.assertTrue(os.path.samestat(original, lock.stat()))
                self.assertEqual(lock.read_bytes(), b'existing lock')

    def test_publication_requires_update_access_to_existing_lock(self):
        destination = self.root / 'scene'
        lock = self.root / '.scene.rig.lock'
        lock.write_bytes(b'preserve')
        real_open = os.open

        def deny_update(path, flags, *args, **kwargs):
            if Path(path).name == lock.name and flags & os.O_RDWR:
                raise PermissionError(str(lock))
            return real_open(path, flags, *args, **kwargs)

        with patch('os.open', side_effect=deny_update), self.assertRaises(RigError) as refused:
            EditorRepository.create(self.source, destination)
        self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
        self.assertNotIn(str(lock), str(refused.exception.report))
        self.assertFalse(destination.exists())
        self.assertEqual(lock.read_bytes(), b'preserve')

    def test_repository_lock_name_boundary(self):
        archive = self.root / 'source.zip'
        self.repo.archive(archive)
        limit = 255 if os.name == 'nt' else os.pathconf(self.root, 'PC_NAME_MAX')
        operations = {
            'create': lambda path: EditorRepository.create(self.source, path),
            'copy': self.repo.save_as,
            'restore': lambda path: EditorRepository.restore_archive(archive, path),
        }
        for name, publish in operations.items():
            with self.subTest(operation=name):
                parent = self.root / name
                # Include a multibyte character on a byte-limited filesystem.
                suffix = 'é' if sys.platform.startswith('linux') else 'x'
                length = limit - len('.rig.lock') - 1 - len(suffix.encode())
                longest = parent / ('a' * length + suffix)
                published = publish(longest)
                self.assertEqual(published.checkpoint(0)['revision'], 0)
                too_long = parent / (longest.name + 'a')
                with self.assertRaises(RigError) as refused:
                    publish(too_long)
                self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
                self.assertFalse(too_long.exists())

    def test_export_rejects_case_alias_before_creating_parents(self):
        alias = self.repo.root.with_name(self.repo.root.name.swapcase())
        spelling = nullcontext()
        if not alias.exists():
            # On case-sensitive volumes preserve the alias spelling, leaving
            # directory identity checks to the real filesystem.
            alias.symlink_to(self.repo.root, target_is_directory=True)
            resolve = Path.resolve

            def preserve_case(path, *args, **kwargs):
                if path.is_relative_to(alias):
                    return path
                return resolve(path, *args, **kwargs)

            spelling = patch.object(Path, 'resolve', preserve_case)

        self.assertTrue(alias.samefile(self.repo.root))
        revision = alias / 'revisions' / '00000000'
        with spelling:
            for path, publish in (
                (revision / 'backup.zip', self.repo.archive),
                (revision / 'new' / 'nested' / 'backup.zip', self.repo.archive),
                (revision / 'copy' / 'nested' / 'project', self.repo.save_as),
            ):
                with self.subTest(path=path.relative_to(revision)):
                    with self.assertRaises(RigError) as refused:
                        publish(path)
                    self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
                    self.assertFalse(path.exists())
        self.assertFalse((revision / 'new').exists())
        self.assertFalse((revision / 'copy').exists())
        self.repo.archive(self.root / 'outside.zip')

    def test_archive_rechecks_ancestry_before_publication(self):
        import editor3d_repository as module

        parent = self.root.resolve() / 'exports'
        parent.mkdir()
        moved = self.repo.root / 'revisions' / '00000000' / 'moved'
        verify = EditorRepository.verify_archive

        def redirect(stream):
            receipt = verify(stream)
            parent.rename(moved)
            if os.name == 'nt':
                subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(parent), str(moved)],
                               check=True, capture_output=True)
            else:
                parent.symlink_to(moved, target_is_directory=True)
            return receipt

        with patch.object(EditorRepository, 'verify_archive', side_effect=redirect), \
             patch.object(module, 'publish_verified_file', wraps=module.publish_verified_file) as publish, \
             self.assertRaises(RigError):
            self.repo.archive(parent / 'backup.zip')
        publish.assert_not_called()
        self.assertFalse((moved / 'backup.zip').exists())

    def test_save_as_rejects_resolved_descendant_before_creating_parents(self):
        untouched = self.repo._all_files()
        alias = self.root / 'source-alias'
        if os.name == 'nt':
            subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(self.repo.root)],
                           check=True, capture_output=True)
        else:
            alias.symlink_to(self.repo.root, target_is_directory=True)
        for parent in (self.repo.root, alias, self.root / 'absent' / '..' / self.repo.root.name):
            with self.assertRaises(RigError) as refused:
                self.repo.save_as(parent / 'new-parent' / 'export')
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
            with self.assertRaises(RigError) as refused:
                self.repo.archive(parent / 'new-parent' / 'export.zip')
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_DESTINATION')
        self.assertFalse((self.repo.root / 'new-parent').exists())
        self.assertFalse((self.root / 'absent').exists())
        self.assertEqual(self.repo._all_files(), untouched)

    def test_save_as_rechecks_created_parent_before_staging(self):
        parent = self.root.resolve() / 'exports'
        original = Path.mkdir
        before = set(self.repo.root.iterdir())

        def redirect(target, *args, **kwargs):
            if target == parent:
                if os.name == 'nt':
                    subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(parent), str(self.repo.root)],
                                   check=True, capture_output=True)
                else:
                    parent.symlink_to(self.repo.root, target_is_directory=True)
            return original(target, *args, **kwargs)

        with patch.object(Path, 'mkdir', autospec=True, side_effect=redirect), self.assertRaises(RigError) as caught:
            self.repo.save_as(parent / 'copy')
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_DESTINATION')
        self.assertEqual(set(self.repo.root.iterdir()), before)

    @unittest.skipUnless(os.name == 'posix', 'Windows pins directory names against rename.')
    def test_save_as_keeps_copy_in_pinned_parent_during_publication(self):
        import editor3d_repository as module
        parent = self.root.resolve() / 'exports'
        parent.mkdir()
        admitted = self.root / 'admitted'
        rename = module._rename_no_replace

        def redirect(*args, **kwargs):
            parent.rename(admitted)
            parent.symlink_to(self.repo.root, target_is_directory=True)
            return rename(*args, **kwargs)

        with patch.object(module, '_rename_no_replace', side_effect=redirect), self.assertRaises(RigError):
            self.repo.save_as(parent / 'copy')
        self.assertFalse((self.repo.root / 'copy').exists())
        self.assertEqual(EditorRepository(admitted / 'copy').snapshot(), self.repo.snapshot())

    def test_save_as_and_archive_restore_preserve_all_revisions_and_bytes(self):
        self.repo.apply(0,self.move(4),'edit');self.repo.undo(1,'undo')
        clone=self.repo.save_as(self.root/'copy')
        self.assertEqual(clone.snapshot(),self.repo.snapshot())
        self.repo.archive(self.root/'archive.zip')
        restored=EditorRepository.restore_archive(self.root/'archive.zip',self.root/'restored')
        self.assertEqual(restored.history(),self.repo.history())
        self.assertEqual(restored.snapshot(),self.repo.snapshot())
        self.assertEqual(self.mesh_x(restored.redo(2,'redo-restored')),4)

    def test_archive_checks_portable_basename_before_creating_parent(self):
        exports = self.root / 'exports'
        for name in ('aux.zip', 'CoM1.backup.zip', 'project?.zip', 'project.zip.'):
            with self.subTest(name=name):
                with self.assertRaises(RigError) as caught:
                    self.repo.archive(exports / name)
                self.assertEqual(caught.exception.report['code'], 'RIG_PATH')
                self.assertFalse(exports.exists())

        exported = self.repo.archive(exports / 'project.zip')
        path = exported['archive']
        self.assertEqual(EditorRepository.verify_archive(path)['head']['revision'], exported['revision'])
        restored = EditorRepository.restore_archive(path, self.root / 'restored')
        self.assertEqual(restored.snapshot(), self.repo.snapshot())

    def test_archive_verify_and_restore_work_through_symlinked_parent(self):
        base = self.root.resolve()
        real = base / 'real-exports'
        real.mkdir()
        alias = base / 'linked-exports'
        if os.name == 'nt':
            subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(real)],
                           check=True, capture_output=True)
        else:
            alias.symlink_to(real, target_is_directory=True)
        archive_path = alias / 'nested' / 'project.zip'
        exported = self.repo.archive(archive_path)
        self.assertEqual(Path(exported['archive']), real / 'nested' / 'project.zip')
        self.assertTrue((real / 'nested' / 'project.zip').is_file())
        receipt = EditorRepository.verify_archive(archive_path)
        self.assertEqual(receipt['head']['revision'], self.repo.snapshot()['revision'])
        restored = EditorRepository.restore_archive(archive_path, alias / 'restored')
        self.assertEqual(restored.snapshot(), self.repo.snapshot())
        with self.assertRaises(RigError) as existing:
            self.repo.archive(archive_path)
        self.assertEqual(existing.exception.report['code'], 'EDITOR3D_DESTINATION')
        with self.assertRaises(RigError) as missing:
            EditorRepository.verify_archive(alias / 'missing-dir' / 'nope.zip')
        self.assertEqual(missing.exception.report['code'], 'EDITOR3D_ARCHIVE')
        self.assertNotIn(base.name, str(missing.exception.report))
        link_file = alias / 'nested' / 'link.zip'
        try:
            link_file.symlink_to(real / 'nested' / 'project.zip')
        except OSError:
            pass
        else:
            with self.assertRaises(RigError):
                EditorRepository.verify_archive(link_file)
            with self.assertRaises(RigError):
                EditorRepository.restore_archive(link_file, alias / 'link-restored')
        raced_parent = alias / 'raced'
        original_mkdir = Path.mkdir

        def swap_parent(target, *args, **kwargs):
            if target == raced_parent:
                if os.name == 'nt':
                    subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(target), str(self.repo.root)],
                                   check=True, capture_output=True)
                else:
                    target.symlink_to(self.repo.root, target_is_directory=True)
                return
            return original_mkdir(target, *args, **kwargs)

        with patch.object(Path, 'mkdir', autospec=True, side_effect=swap_parent), \
             self.assertRaises(RigError) as swapped:
            self.repo.archive(raced_parent / 'inside.zip')
        self.assertEqual(swapped.exception.report['code'], 'EDITOR3D_DESTINATION')
        self.assertFalse((self.repo.root / 'inside.zip').exists())

    def test_existing_restore_destination_is_preserved(self):
        self.repo.archive(self.root/'archive.zip');destination=self.root/'existing';destination.mkdir()
        with self.assertRaises(RigError):EditorRepository.restore_archive(self.root/'archive.zip',destination)
        self.assertTrue(destination.is_dir());self.assertEqual(list(destination.iterdir()),[])

    def test_archive_requires_head_stacks_derived_from_committed_actions(self):
        self.repo.apply(0, self.move(), 'move')
        self.repo.restore_revision(0, 1, 'restore')
        self.repo.undo(2, 'undo-restore')
        archive = self.root / 'valid.zip'
        self.repo.archive(archive)
        with zipfile.ZipFile(archive) as source:
            members = {name: source.read(name) for name in source.namelist()}
        head = json.loads(members['HEAD.json'])
        self.assertEqual((head['undo'], head['redo']), ([0], [2]))
        head['redo'] = [1]
        members['HEAD.json'] = json.dumps(head).encode()
        receipt = json.loads(members['archive-receipt.json'])
        receipt['head'] = head
        receipt['files']['HEAD.json'] = dict(bytes=len(members['HEAD.json']),
                                             sha256=hashlib.sha256(members['HEAD.json']).hexdigest())
        members['archive-receipt.json'] = json.dumps(receipt).encode()
        invalid = self.root / 'invalid-history.zip'
        with zipfile.ZipFile(invalid, 'w') as output:
            for name, data in members.items():
                output.writestr(name, data)
        with self.assertRaises(RigError) as refused:
            EditorRepository.verify_archive(invalid)
        self.assertEqual(refused.exception.report['code'], 'EDITOR3D_ARCHIVE')
        self.assertEqual(refused.exception.__cause__.report['code'], 'EDITOR3D_HISTORY')
        destination = self.root / 'restored'
        with self.assertRaises(RigError):
            EditorRepository.restore_archive(invalid, destination)
        self.assertFalse(destination.exists())
        restored = EditorRepository.restore_archive(archive, destination)
        self.assertEqual(self.mesh_x(restored.redo(3, 'redo-restore')), 2)

    # Scale down the per-record ceiling so the combined receipt crosses it
    # without requiring thousands of file writes on every platform.
    @patch('editor3d_repository.MAX_METADATA_BYTES', 32 * 1024)
    def test_archive_round_trips_long_paths_across_revisions(self):
        from scene3d_contracts import canonical_bytes

        manifest = self.source / 'project.json'
        project = json.loads(manifest.read_bytes())
        prefix = ('界' * 40 + '/') * 2
        (self.source / prefix).mkdir(parents=True)
        for index in range(24):
            name = prefix + f'{index}.txt'
            (self.source / name).write_bytes(b'audit')
            project['provenance']['inputs'].append(dict(path=name, sha256=hashlib.sha256(b'audit').hexdigest()))
        manifest.write_bytes(canonical_bytes(project))
        repo = EditorRepository.create(self.source, self.root / 'long')
        for revision in range(3):
            repo.restore_revision(0, revision, f'copy-{revision}')
        archive = self.root / 'long.zip'
        repo.archive(archive)
        restored = EditorRepository.restore_archive(archive, self.root / 'restored-long')
        self.assertEqual(restored.snapshot(), repo.snapshot())

        # Valid JSON padding cannot expand a receipt arbitrarily.
        padded = io.BytesIO()
        with zipfile.ZipFile(archive) as saved, zipfile.ZipFile(padded, 'w') as output:
            for name in saved.namelist():
                data = saved.read(name)
                if name == 'archive-receipt.json':
                    self.assertGreater(len(data), 32 * 1024)
                    data += b' ' * (64 * 1024)
                output.writestr(name, data)
        with self.assertRaisesRegex(RigError, 'excessive archive receipt'):
            repo.verify_archive(padded)

    def test_archive_restores_repetitive_native_provenance_bytes(self):
        from scene3d_contracts import canonical_bytes

        name = 'source-audit.txt'
        payload = b'Native capture log\n' + b' ' * (4 * 1024 * 1024)
        (self.source / name).write_bytes(payload)
        project_path = self.source / 'project.json'
        project = json.loads(project_path.read_bytes())
        project['budgets']['max_bytes'] = 8 * 1024 * 1024
        project['provenance']['inputs'].append(dict(path=name, sha256=hashlib.sha256(payload).hexdigest()))
        project_path.write_bytes(canonical_bytes(project))
        source = EditorRepository.create(self.source, self.root / 'editor-with-audit')

        archive = self.root / 'audit.zip'
        source.archive(archive)
        with zipfile.ZipFile(archive) as zipped:
            entry = zipped.getinfo('revisions/00000000/native/' + name)
            self.assertEqual(entry.compress_type, zipfile.ZIP_STORED)
        restored = EditorRepository.restore_archive(archive, self.root / 'restored-audit')
        snapshot = restored.snapshot()
        self.assertEqual(snapshot['sha256'], source.snapshot()['sha256'])
        self.assertEqual(restored.read_file(name, snapshot['sha256']), payload)

    def test_archive_rejects_bytes_changed_after_verification(self):
        original = EditorRepository.verify_archive
        before = self.repo.snapshot()
        destination = self.root/'changed-after-verification.zip'
        def change_verified_input(source):
            receipt = original(source)
            # Exercise the actual admitted file, including the historical
            # path-based implementation used as this regression's control.
            if hasattr(source, 'seek'):
                source.seek(0); source.write(b'UNVERIFIED ARCHIVE REPLACEMENT'); source.truncate(); source.flush()
            else:
                Path(source).write_bytes(b'UNVERIFIED ARCHIVE REPLACEMENT')
            return receipt
        with patch.object(EditorRepository, 'verify_archive', side_effect=change_verified_input):
            with self.assertRaises((ValueError, RigError)):
                self.repo.archive(destination)
        self.assertFalse(destination.exists())
        self.assertEqual(self.repo.snapshot(), before)

    def test_archive_racing_destination_preserves_foreign_bytes(self):
        import editor3d_repository as module
        original = module.publish_verified_file
        destination = self.root/'racing-archive.zip'
        def race(source_fd, target, **kwargs):
            Path(target).write_bytes(b'foreign archive destination')
            return original(source_fd, target, **kwargs)
        with patch.object(module, 'publish_verified_file', side_effect=race):
            with self.assertRaises(RigError):
                self.repo.archive(destination)
        self.assertEqual(destination.read_bytes(), b'foreign archive destination')

    def test_archive_publishes_only_in_admitted_destination_parent(self):
        import editor3d_repository as module

        parent = self.root / 'exports'
        parent.mkdir()
        admitted = self.root / 'original-exports'
        publish = module.publish_verified_file

        def change_parent(source_fd, target, **kwargs):
            parent.rename(admitted)
            parent.mkdir()
            return publish(source_fd, target, **kwargs)

        with patch.object(module, 'publish_verified_file', side_effect=change_parent), self.assertRaises(RigError):
            self.repo.archive(parent / 'archive.zip')
        self.assertEqual(list(admitted.iterdir()), [])
        self.assertEqual(list(parent.iterdir()), [])

    def test_archive_cleanup_failure_reports_the_committed_verified_archive(self):
        import editor3d_repository as module
        original = module.publish_verified_file
        destination = self.root/'committed-archive.zip'
        def cleanup_failure(source_fd, target, **kwargs):
            receipt = original(source_fd, target, **kwargs)
            raise module.VerifiedFileCleanupError(receipt)
        with patch.object(module, 'publish_verified_file', side_effect=cleanup_failure):
            result = self.repo.archive(destination)
        self.assertTrue(result['cleanup_pending'])
        self.assertEqual(result['sha256'], hashlib.sha256(destination.read_bytes()).hexdigest())
        self.assertEqual(EditorRepository.verify_archive(destination)['head']['revision'], result['revision'])

    def test_setup_write_failure_rolls_back(self):
        import editor3d_repository as module
        write = module._write_metadata

        def full(path, value):
            if value.get('stage_identity'):
                raise OSError('disk full')
            write(path, value)

        with patch.object(module, '_write_metadata', side_effect=full), self.assertRaises(RigError) as caught:
            self.repo.apply(0, self.move(), 'full')
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertFalse(self.repo.recovery())
        self.assertFalse(list((self.repo.root / 'revisions').glob('.editor-*')))
        self.repo.apply(0, self.move(), 'retry')

    def test_setup_write_failure_uses_null_identity_rmdir_without_discard_rename(self):
        import editor3d_repository as module
        write = module._write_metadata

        def full(path, value):
            if path.parent.name == 'journal' and value.get('stage_identity') is not None:
                raise OSError(errno.ENOSPC, 'disk full')
            write(path, value)

        with patch.object(module, '_write_metadata', side_effect=full), \
             patch.object(module, '_rename_no_replace', wraps=module._rename_no_replace) as rename, \
             patch.object(module.shutil, 'rmtree', side_effect=PermissionError('interrupted cleanup')):
            with self.assertRaises(RigError) as caught:
                self.repo.apply(0, self.move(), 'full-setup')
        self.assertIsInstance(caught.exception.__cause__, OSError)
        rename.assert_not_called()
        self.assertFalse(list(self.repo.root.parent.glob('.editor-discard-*')))
        self.assertFalse(list((self.repo.root / 'revisions').glob('.editor-*')))
        self.assertFalse(self.repo.recovery())
        saved = self.repo.apply(0, self.move(7), 'retry-after-setup-enospc')
        self.assertEqual(saved['revision'], 1)
        self.assertEqual(self.mesh_x(saved), 7)

    def test_verified_journal_write_failure_rolls_back_unverified_build(self):
        import editor3d_repository as module
        write = module._write_metadata
        before = self.repo.snapshot()

        def full(path, value):
            if path.parent.name == 'journal' and value.get('status') == 'verified':
                raise OSError(errno.ENOSPC, 'disk full')
            write(path, value)

        with patch.object(module, '_write_metadata', side_effect=full):
            with self.assertRaises(RigError) as caught:
                self.repo.apply(0, self.move(6), 'full-verified')
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(self.repo.snapshot()['sha256'], before['sha256'])
        self.assertFalse(self.repo.recovery())
        self.assertFalse(list((self.repo.root / 'revisions').glob('.editor-*')))
        self.assertFalse(list(self.repo.root.parent.glob('.editor-discard-*')))
        saved = self.repo.apply(0, self.move(9), 'retry-after-verified-enospc')
        self.assertEqual(saved['revision'], 1)
        self.assertEqual(self.mesh_x(saved), 9)

    def test_verified_journal_sync_failure_preserves_persisted_verified_stage(self):
        import editor3d_repository as module
        sync = module._sync_directory
        journal_dir = self.repo.root / 'journal'
        fail_next_journal_sync = False
        replace = module._replace_metadata

        def track_replace(path, payload, *, directory=None):
            nonlocal fail_next_journal_sync
            replace(path, payload, directory=directory)
            if path.parent == journal_dir and json.loads(payload.decode('utf-8')).get('status') == 'verified':
                fail_next_journal_sync = True

        def fail_sync(path):
            nonlocal fail_next_journal_sync
            if fail_next_journal_sync and Path(path) == journal_dir:
                fail_next_journal_sync = False
                raise OSError(errno.EIO, 'journal dir sync failed')
            sync(path)

        with patch.object(module, '_replace_metadata', side_effect=track_replace), \
             patch.object(module, '_sync_directory', side_effect=fail_sync):
            with self.assertRaises(RigError) as caught:
                self.repo.apply(0, self.move(11), 'sync-verified')
        self.assertIsInstance(caught.exception.__cause__, OSError)
        reopened = EditorRepository(self.repo.root)
        attempt, = reopened.recovery()
        self.assertEqual(attempt['status'], 'verified')
        self.assertTrue(attempt['can_recover'])
        recovered = reopened.recover('sync-verified', 0)
        self.assertEqual(recovered['revision'], 1)
        self.assertEqual(self.mesh_x(recovered), 11)

    def test_setup_exit_preserves_foreign_and_legacy_stages(self):
        import editor3d_repository as module
        script = """import os, sys, editor3d_repository as module
repo = module.EditorRepository(sys.argv[1])
module._stage_identity = lambda stage: os._exit(17)
repo.transact_native(0, 'setup', {}, lambda *args: None)
"""
        for empty in (False, True):
            repo = EditorRepository.create(self.source, self.root / f'exit-{empty}')
            result = subprocess.run([sys.executable, '-c', script, str(repo.root)], timeout=20,
                env={**os.environ, 'PYTHONPATH': str(Path(module.__file__).parent)})
            self.assertEqual(result.returncode, 17)
            repo = EditorRepository(repo.root)
            journal, = (repo.root / 'journal').glob('*.json')
            original = journal.read_bytes()
            item = json.loads(original)
            self.assertIsNone(item.pop('stage_identity'))
            stage = repo.root / 'revisions' / item['stage']
            marker, = stage.iterdir()
            journal.write_text(json.dumps(item))
            with self.assertRaises(RigError):
                repo.discard_incomplete('setup', 0)
            self.assertTrue(marker.is_dir())
            journal.write_bytes(original)
            for folder in (marker, stage):
                foreign = folder / 'foreign'
                foreign.write_bytes(b'keep')
                with self.assertRaises(RigError):
                    repo.discard_incomplete('setup', 0)
                self.assertEqual(foreign.read_bytes(), b'keep')
                self.assertTrue(marker.is_dir())
                foreign.unlink()
            if empty:
                marker.rmdir()
            repo.discard_incomplete('setup', 0)
            self.assertFalse(stage.exists())
            repo.apply(0, self.move(), 'retry')

    def test_readers_refuse_replaced_root_or_project_identity(self):
        root = self.repo.root
        initial = self.repo.begin_drag(0)
        root.rename(self.root / 'original')
        replacement = EditorRepository.create(self.source, root)
        metadata = root / 'repository.json'
        metadata.write_bytes((self.root / 'original/repository.json').read_bytes())
        for kind in ('directory', 'metadata'):
            if kind == 'metadata':
                self.repo = EditorRepository(root)
                self.repo.begin_drag(0)
                metadata.write_text(json.dumps(dict(replacement._metadata, id='changed')))
            for action in (self.repo.snapshot, self.repo.history, self.repo.recovery,
                           lambda: self.repo.native_snapshot(0, initial['sha256']),
                           lambda: self.repo.read_file('triangle.obj', initial['sha256']),
                           lambda: self.repo.preview_drag(self.move())):
                with self.subTest(kind=kind, action=action):
                    with self.assertRaises(RigError) as caught:
                        action()
                    self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')

    def test_snapshot_rechecks_identity_after_reading_the_bundle(self):
        load = self.repo._bundle

        def replace_metadata(record):
            bundle = load(record)
            (self.repo.root / 'repository.json').write_text(json.dumps(dict(self.repo._metadata, id='changed')))
            return bundle

        with patch.object(self.repo, '_bundle', side_effect=replace_metadata), self.assertRaises(RigError) as caught:
            self.repo.snapshot()
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')

    def test_writer_refuses_replaced_root_or_project_identity(self):
        original = self.repo.snapshot()
        root = self.repo.root
        root.rename(self.root / 'moved')
        replacement = EditorRepository.create(self.source, root, identifier='replacement')
        self.assertEqual(replacement.snapshot(), original)
        metadata = root / 'repository.json'
        for kind in ('both', 'directory', 'id'):
            if kind == 'directory':
                metadata.write_bytes((self.root / 'moved/repository.json').read_bytes())
            if kind == 'id':
                self.repo = EditorRepository(root)
                metadata.write_text(json.dumps(dict(self.repo._metadata, id='changed')))
            for action in (lambda: self.repo.apply(0, self.move(), 'stale'),
                           lambda: self.repo.checkpoint(0), lambda: self.repo.undo(0, 'undo'),
                           lambda: self.repo.transact_native(0, 'native', {}, lambda *args: None),
                           lambda: self.repo.save_as(self.root / 'copy'), lambda: self.repo.archive(self.root / 'export')):
                with self.subTest(kind=kind, action=action), self.assertRaises(RigError) as caught:
                    action()
                self.assertEqual(caught.exception.report['code'], 'EDITOR3D_PATH')
        self.assertEqual(EditorRepository(root).snapshot(), original)
        self.assertFalse((root / 'checkpoint.json').exists())

    def test_journal_slot_reserved_before_builder_runs(self):
        for ceiling in (11, 12):
            repo = EditorRepository.create(self.source, self.root / str(ceiling), limits={'max_files': ceiling})
            def stop(*args):
                raise SystemExit
            if ceiling == 11:
                with self.assertRaisesRegex(RigError, 'journal'):
                    repo.transact_native(0, 'stop', {}, stop)
            else:
                with self.assertRaises(SystemExit):
                    repo.transact_native(0, 'stop', {}, stop)
                repo.discard_incomplete('stop', 0)
            self.assertFalse(repo.recovery())
            repo.archive(self.root / f'{ceiling}.zip')
            self.assertEqual(repo.save_as(self.root / f'copy-{ceiling}').snapshot(), repo.snapshot())

    def test_interrupted_metadata_replace_releases_reserved_slot(self):
        child = """import os, sys
from pathlib import Path
from editor3d_repository import EditorRepository
repo = EditorRepository(sys.argv[1])
replace = os.replace
def stop(source, target, **kwargs):
    path = Path(target)
    if (sys.argv[2] == 'first' and path.parent.name == 'journal'
            or sys.argv[2] == 'journal' and path.parent.name == 'journal' and path.exists()
            or path.name == sys.argv[2]):
        os._exit(41)
    replace(source, target, **kwargs)
os.replace = stop
if sys.argv[2] == 'checkpoint.json':
    repo.checkpoint(0)
elif sys.argv[2] == 'autosave.json':
    repo.request_autosave()
    repo.autosave(force=True)
elif sys.argv[2] == 'HEAD.json':
    import json
    repo.apply(0, json.loads(sys.argv[3]), 'stop')
else:
    repo.transact_native(0, 'stop', {}, lambda *args: None)
"""
        for target in ('first', 'journal', 'checkpoint.json', 'autosave.json', 'HEAD.json'):
            with self.subTest(target=target):
                limits = {} if target == 'HEAD.json' else {'max_files': 12}
                repo = EditorRepository.create(self.source, self.root / target, limits=limits)
                result = subprocess.run([sys.executable, '-c', child, str(repo.root), target, json.dumps(self.move())],
                    timeout=20,
                    env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')})
                self.assertEqual(result.returncode, 41)
                reopened = EditorRepository(repo.root)
                if target == 'journal':
                    reopened.discard_incomplete('stop', 0)
                elif target == 'HEAD.json':
                    self.assertEqual(reopened.recover('stop', 0)['revision'], 1)
                else:
                    reopened.checkpoint(0)
                self.assertFalse(reopened.recovery())
                self.assertFalse(list(repo.root.rglob('.editor-write-*')))
                reopened.archive(self.root / f'{target}.zip')
                self.assertEqual(reopened.save_as(self.root / f'copy-{target}').snapshot(), repo.snapshot())

    def test_interrupted_write_preserves_unrelated_files(self):
        journal = self.repo.root / 'journal'
        foreign = journal / '.unrelated.tmp'
        foreign.write_bytes(b'keep')
        stage = journal / ('.editor-write-' + 'a' * 32)
        stage.mkdir()
        other = stage / ('b' * 32 + '.tmp')
        other.write_bytes(b'keep')
        with self.assertRaisesRegex(RigError, 'Unexpected metadata write contents'):
            self.repo.checkpoint(0)
        self.assertEqual(other.read_bytes(), b'keep')
        other.unlink()
        self.repo.checkpoint(0)
        self.assertFalse(stage.exists())
        self.assertEqual(foreign.read_bytes(), b'keep')

    def test_reimport_requires_active_scene_and_retains_native_budget(self):
        import shutil
        from scene3d_contracts import canonical_bytes
        saved = self.repo.apply(0, self.move(9), 'move')
        native = self.repo.native_snapshot(1, saved['sha256'])
        copy = self.root / 'working'
        shutil.copytree(native['root'], copy)
        with self.assertRaisesRegex(RigError, 'scene_path'):
            EditorRepository.create(copy, self.root / 'ambiguous')
        project = copy / 'project.json'
        data = json.loads(project.read_bytes())
        self.assertEqual(len(saved['inventory']), 11)
        data['budgets']['max_files'] = 11
        project.write_bytes(canonical_bytes(data))
        small = EditorRepository.create(copy, self.root / 'small', scene_path=native['scene_path'])
        with self.assertRaisesRegex(RigError, 'budgets'):
            small.apply(0, self.move(10), 'full')
        data['budgets']['max_files'] = 256
        project.write_bytes(canonical_bytes(data))
        continued = EditorRepository.create(copy, self.root / 'continued', scene_path=native['scene_path'])
        self.assertEqual(self.mesh_x(continued.snapshot()), 9)
        self.assertEqual(self.mesh_x(continued.apply(0, self.move(10), 'next')), 10)
        self.assertEqual(self.repo.snapshot(), saved)

    def test_replay_requires_original_parent_and_digest(self):
        before = self.repo.snapshot()
        first = self.repo.apply(0, self.move(), 'edit', expected_sha256=before['sha256'])
        undone = self.repo.undo(1, 'undo', expected_sha256=first['sha256'])
        latest = self.repo.redo(2, 'redo', expected_sha256=undone['sha256'])
        for operation, parent, result in (
                (lambda rev, digest: self.repo.apply(rev, self.move(), 'edit', expected_sha256=digest), before, first),
                (lambda rev, digest: self.repo.undo(rev, 'undo', expected_sha256=digest), first, undone),
                (lambda rev, digest: self.repo.redo(rev, 'redo', expected_sha256=digest), undone, latest)):
            self.assertEqual(operation(parent['revision'], parent['sha256']), result)
            for rev, digest in ((3, latest['sha256']), (parent['revision'], '0' * 64)):
                with self.assertRaises(RigError) as caught:
                    operation(rev, digest)
                self.assertEqual(caught.exception.report['code'], 'EDITOR3D_IDEMPOTENCY')
        self.assertEqual(self.repo.snapshot(), latest)

    def test_archive_repeatable_and_destination_errors_private(self):
        archive = self.root / 'one.zip'
        first = self.repo.archive(archive)
        second = self.repo.archive(self.root / 'two.zip')
        self.assertEqual(first['sha256'], second['sha256'])
        with zipfile.ZipFile(archive) as saved:
            for entry in saved.infolist():
                self.assertEqual(entry.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(entry.external_attr >> 16, 0o100600)
        destination = self.root / ('x' * 300)
        for operation in (self.repo.archive, self.repo.save_as, lambda path: EditorRepository.create(self.source, path),
                          lambda path: EditorRepository.restore_archive(archive, path)):
            with self.assertRaises(RigError) as caught:
                operation(destination)
            self.assertNotIn(self.root.name, str(caught.exception.report))
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_ARCHIVE')
        payload = archive.read_bytes()
        with patch.object(Path, 'open', side_effect=PermissionError(str(destination))), self.assertRaises(RigError) as caught:
            EditorRepository.restore_archive(io.BytesIO(payload), self.root / 'bad')
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_ARCHIVE')
        self.assertNotIn(self.root.name, str(caught.exception.report))
        self.assertFalse((self.root / 'bad').exists())

    def archive_with_extras(self, repository):
        archive = self.root / 'valid.zip'
        repository.archive(archive)
        with zipfile.ZipFile(archive) as source:
            members = {name: source.read(name) for name in source.namelist()}
        receipt = members.pop('archive-receipt.json')

        def modified(names, mode=0, payload=b'x', compression=zipfile.ZIP_STORED):
            stream = io.BytesIO()
            metadata = json.loads(receipt)
            with zipfile.ZipFile(stream, 'w') as output:
                for name, data in members.items():
                    output.writestr(name, data)
                for name in names:
                    info = zipfile.ZipInfo(name)
                    info.external_attr = mode << 16
                    output.writestr(info, payload, compress_type=compression)
                    metadata['files'][name] = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                output.writestr('archive-receipt.json', json.dumps(metadata))
            return stream

        return modified

    def test_archive_counts_distinct_payload_entries_before_restore(self):
        repo = EditorRepository.create(self.source, self.root / 'small', limits={'max_files': 13})
        modified = self.archive_with_extras(repo)
        # Only parents of payload files survive extraction (journal/ is empty).
        parents = {parent for name in repo._all_files() for parent in Path(name).parents if parent != Path('.')}
        depth = 4 * 13 - 13 - len(parents)
        for extra in (0, 1):
            prefix = 'd/' * (depth + extra)
            archive = modified([prefix + 'first', prefix + 'second'])
            if extra:
                with self.assertRaisesRegex(RigError, 'directory-entry budget'):
                    repo.verify_archive(archive)
            else:
                repo.verify_archive(archive)
                restored = EditorRepository.restore_archive(archive, self.root / 'exact')
                self.assertEqual(len(list(restored.root.rglob('*'))), 52)

    def test_archive_rejects_conflicting_paths_and_unsafe_members(self):
        modified = self.archive_with_extras(self.repo)
        self.repo.verify_archive(modified(['plain/sub', 'plain/other']))
        for name in ('journal', 'failed', 'JOURNAL', 'Failed/entry', 'checkpoint.json/file', 'AUTOSAVE.JSON'):
            with self.subTest(name=name):
                conflict = modified([name])
                with self.assertRaisesRegex(RigError, 'Conflicting'):
                    self.repo.verify_archive(conflict)
                destination = self.root / 'conflict'
                with self.assertRaisesRegex(RigError, 'Conflicting'):
                    EditorRepository.restore_archive(conflict, destination)
                self.assertFalse(destination.exists())
        foreign = modified(['journal/foreign.json'], payload=b'{}')
        with self.assertRaisesRegex(RigError, 'Malformed transaction journal'):
            EditorRepository.restore_archive(foreign, self.root / 'foreign')
        self.assertFalse((self.root / 'foreign').exists())
        for names, message in ((['a', 'a/b'], 'Conflicting'), (['a/b', 'A'], 'Conflicting'),
                               (['Dir/x', 'dir/y'], 'Conflicting'), (['é/x', 'e\u0301/y'], 'Conflicting'),
                               (['Foo', 'foo'], 'Conflicting'), (['é' * 128 + '/x'], 'too long'),
                               (['x' * 256], 'too long'), (['../escape'], 'unsafe'),
                               (['.editor-write-' + 'a' * 32 + '/payload'], 'private metadata'),
                               (['journal/.editor-write-' + 'b' * 32], 'private metadata'),
                               (['revisions/extra'], 'outside its committed')):
            with self.subTest(names=names), self.assertRaises(RigError) as caught:
                self.repo.verify_archive(modified(names))
            self.assertIn(message, str(caught.exception.__cause__))
        for mode in (0o120777, 0o060000):
            with self.subTest(mode=mode), self.assertRaisesRegex(RigError, 'Unsafe'):
                self.repo.verify_archive(modified(['member'], mode))
        with self.assertRaisesRegex(RigError, 'excessively compressed'):
            self.repo.verify_archive(modified(['dense'], payload=bytes(4 * 1024**2), compression=zipfile.ZIP_DEFLATED))
        # CP437 encoded member with a matching Unicode receipt and no UTF-8 flag.
        class LegacyName(zipfile.ZipInfo):
            def _encodeFilenameFlags(self):
                return self.filename.encode('cp437'), 0

        with patch('zipfile.ZipInfo', LegacyName):
            legacy = modified(['é'])
        with self.assertRaisesRegex(RigError, 'encoding'):
            self.repo.verify_archive(legacy)

    def test_archive_rejects_forged_deflate_lengths_and_truncation(self):
        receipt = json.dumps({'schema_version': 1, 'kind': 'editor3d-archive', 'files': {}, 'head': {}}).encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('archive-receipt.json', receipt + b' ' * (8 * 1024 * 1024))
        forged = bytearray(buffer.getvalue())
        central = forged.index(b'PK\x01\x02')
        for offset in (14, central + 16): struct.pack_into('<I', forged, offset, zlib.crc32(receipt))
        for offset in (22, central + 24): struct.pack_into('<I', forged, offset, len(receipt))
        with self.assertRaises(RigError): EditorRepository.verify_archive(io.BytesIO(forged))
        path = self.root/'forged.zip'; path.write_bytes(forged)
        with self.assertRaises(RigError): EditorRepository.restore_archive(path, self.root/'forged-restored')
        self.assertFalse((self.root/'forged-restored').exists())
        # Preserve ZIP framing while cutting the actual deflate stream short.
        broken = bytearray(buffer.getvalue())
        name_len, extra_len = struct.unpack_from('<HH', broken, 26)
        compressed_start = 30 + name_len + extra_len
        compressed_size = struct.unpack_from('<I', broken, 18)[0]
        broken[compressed_start + compressed_size - 1] ^= 0x80
        with self.assertRaises(RigError): EditorRepository.verify_archive(io.BytesIO(broken))
        for data in (buffer.getvalue()[:-1], buffer.getvalue()[:40]):
            with self.assertRaises(RigError): EditorRepository.verify_archive(io.BytesIO(data))

    def test_archive_source_symlink_is_rejected_and_restore_uses_snapshot(self):
        path = self.root/'valid.zip'; self.repo.archive(path)
        link = self.root/'link.zip'
        try: link.symlink_to(path)
        except OSError: self.skipTest('symlink creation unavailable')
        with self.assertRaises(RigError): EditorRepository.verify_archive(link)
        with self.assertRaises(RigError): EditorRepository.restore_archive(link, self.root/'symlink-restore')
        original = EditorRepository.verify_archive
        def replace_path(source):
            receipt = original(source)
            path.write_bytes(b'replaced after verification')
            return receipt
        with patch.object(EditorRepository, 'verify_archive', side_effect=replace_path):
            restored = EditorRepository.restore_archive(path, self.root/'snapshot-restore')
        self.assertEqual(restored.snapshot(), self.repo.snapshot())

    def test_archive_directory_count_is_checked_before_zipfile(self):
        self.repo.archive(self.root/'valid.zip')
        data = bytearray((self.root/'valid.zip').read_bytes())
        end = data.rfind(b'PK\x05\x06')
        struct.pack_into('<HH', data, end + 8, 1, 1)
        with patch('editor3d_repository.zipfile.ZipFile', side_effect=AssertionError('directory parsed early')):
            with self.assertRaises(RigError): EditorRepository.verify_archive(io.BytesIO(data))

    def test_revision_budget_rejects_new_edit_preserving_history(self):
        bounded=EditorRepository.create(self.source,self.root/'bounded',limits={'max_revisions':2,'max_history':2})
        bounded.apply(0,self.move(),'first');before=bounded.snapshot()
        with self.assertRaises(RigError):bounded.apply(1,self.move(8),'too-many')
        self.assertEqual(bounded.snapshot(),before)

    def test_repository_symlink_metadata_cannot_overwrite_external_file(self):
        target=self.root/'external';target.write_text('untouched')
        head=self.repo.root/'HEAD.json';head.unlink()
        try:head.symlink_to(target)
        except OSError:self.skipTest('symlink creation unavailable')
        with self.assertRaises(RigError):EditorRepository(self.repo.root)
        self.assertEqual(target.read_text(),'untouched')

    def test_native_snapshot_remains_exact_after_another_edit(self):
        initial=self.repo.snapshot();self.repo.apply(0,self.move(8),'later')
        frozen=self.repo.native_snapshot(0,initial['sha256'])
        self.assertEqual((frozen['root']/'triangle.obj').read_bytes(),(self.source/'triangle.obj').read_bytes())
        with self.assertRaises(RigError):self.repo.native_snapshot(0,'0'*64)

    def test_actual_new_revision_size_is_checked_before_publication(self):
        before=self.repo.snapshot()
        used=sum(p.stat().st_size for p in self.repo.root.rglob('*') if p.is_file())
        base_bytes=sum(r['bytes'] for r in before['inventory'].values())
        self.repo.limits['max_bytes']=used+base_bytes+500
        with self.assertRaises(RigError):self.repo.apply(0,self.move(10),'over-budget')
        self.assertEqual(self.repo.snapshot(),before)
        self.assertFalse((self.repo.root/'revisions/00000001').exists())

    def test_directory_traversal_itself_is_bounded(self):
        from editor3d_repository import _scan
        directory=self.root/'many';directory.mkdir()
        for n in range(17):(directory/str(n)).mkdir()
        limits=dict(self.repo.limits,max_files=4)
        with self.assertRaises(RigError):_scan(directory,limits)

    def test_commit_reads_parent_inventory_once_for_space_estimate(self):
        counts = []
        original_recovery = self.repo.recovery
        original_space = self.repo._space
        with patch.object(self.repo, '_record', wraps=self.repo._record) as read:
            def recovery():
                result = original_recovery()
                read.reset_mock()
                return result

            def space(revision, estimate):
                counts.append(read.call_count)
                return original_space(revision, estimate)

            with patch.object(self.repo, 'recovery', side_effect=recovery), \
                 patch.object(self.repo, '_space', side_effect=space):
                self.repo.apply(0, self.move(), 'estimate')
        self.assertEqual(counts, [1])

    def test_failed_cleanup_keeps_the_attempt_recoverable(self):
        import editor3d_repository as module

        def fail(source, destination, scene):
            destination.mkdir()
            raise ValueError('interrupted build')

        with patch.object(module.shutil, 'rmtree', side_effect=PermissionError('busy stage')):
            with self.assertRaises(RigError):
                self.repo.transact_native(0, 'busy', {}, fail)
        reopened = EditorRepository(self.repo.root)
        attempt, = reopened.recovery()
        self.assertEqual(attempt['status'], 'building')
        reopened.discard_incomplete('busy', 0)
        archive = self.root / 'clean.zip'
        reopened.archive(archive)
        self.assertEqual(EditorRepository.restore_archive(archive, self.root / 'clean').snapshot(),
                         self.repo.snapshot())

    def test_interrupted_build_journals_physical_directory_identity(self):
        child = """import os, sys
from editor3d_repository import EditorRepository
def stop(source, destination, scene):
    os._exit(43)
EditorRepository(sys.argv[1]).transact_native(0, 'identity', {}, stop)
"""
        exited = subprocess.run([sys.executable, '-B', '-c', child, str(self.repo.root)],
                                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts')),
                                capture_output=True, timeout=20)
        self.assertEqual(exited.returncode, 43)
        reopened = EditorRepository(self.repo.root)
        item, = reopened.recovery()
        stage = self.repo.root / 'revisions' / item['stage']
        info = stage.stat(follow_symlinks=False)
        self.assertGreater(info.st_ino, 0)
        self.assertEqual(item['stage_identity'], [info.st_dev, info.st_ino])
        journal, = (self.repo.root / 'journal').glob('*.json')
        original = journal.read_bytes()
        with patch('editor3d_repository._stage_identity', return_value=[info.st_dev, info.st_ino + 1]):
            with self.assertRaises(RigError) as refused:
                reopened.discard_incomplete('identity', 0)
        self.assertEqual(refused.exception.report['code'], 'EDITOR3D_RECOVERY')
        self.assertEqual(journal.read_bytes(), original)
        self.assertTrue(stage.is_dir())
        # Legacy building journals carry no proof that the named directory is theirs.
        legacy = json.loads(original)
        del legacy['stage_identity']
        journal.write_text(json.dumps(legacy), encoding='utf-8')
        with self.assertRaises(RigError):
            reopened.discard_incomplete('identity', 0)
        self.assertTrue(stage.exists())
        self.assertTrue(journal.exists())
        journal.write_bytes(original)
        reopened.discard_incomplete('identity', 0)
        self.assertFalse(stage.exists())

    def test_discard_retains_unadmittable_stages_outside_the_repository(self):
        outside = self.root / 'outside-target'
        outside.mkdir()
        (outside / 'keep.txt').write_bytes(b'keep')
        builders = {
            'alias': "(destination / 'Part.obj').write_bytes(b'a'); (destination / 'part.obj').write_bytes(b'b')",
            'reserved': "(destination / 'aux.tmp').write_bytes(b'x')",
            'link': "os.symlink(sys.argv[2], destination / 'escape', target_is_directory=True)",
        }
        # Detect case-insensitive volumes (including the normal Windows and
        # macOS filesystems). Full Unicode case folding also aliases two names
        # that such volumes can store independently.
        probe = self.root / 'CaseProbe'
        probe.touch()
        if (self.root / 'caseprobe').exists():
            builders['alias'] = "(destination / 'mass.obj').touch(); (destination / 'ma\\u00df.obj').touch()"
        if os.name == 'nt':
            # AUX is a real Windows device. DEL is legal for a local filename
            # and exercises the same portable-name rejection without opening it.
            del builders['reserved']
            builders['nonportable'] = "(destination / ('invalid' + chr(127) + '.obj')).touch()"
        if os.name == 'posix' and os.geteuid() != 0:
            builders['unreadable'] = "(destination / 'unreadable').mkdir(mode=0)"
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
        for name, body in builders.items():
            with self.subTest(stage=name):
                repo = EditorRepository.create(self.source, self.root / ('unadmittable-' + name))
                before = repo.snapshot()
                child = f"""import os
import sys
from editor3d_repository import EditorRepository
repo = EditorRepository(sys.argv[1])
def unverified(source, destination, scene):
    destination.mkdir()
    {body}
    os._exit(47)
repo.transact_native(0, 'interrupted-{name}', {{}}, unverified)
"""
                exited = subprocess.run([sys.executable, '-B', '-c', child, str(repo.root), str(outside)],
                                        env=env, capture_output=True, timeout=20)
                if name == 'link' and os.name == 'nt' and b'WinError 1314' in exited.stderr:
                    self.skipTest('directory symlinks require a Windows privilege')
                self.assertEqual(exited.returncode, 47, exited.stderr)
                reopened = EditorRepository(repo.root)
                item, = reopened.recovery()
                with self.assertRaises(RigError) as blocked:
                    reopened.apply(0, self.move(8), 'blocked-by-recovery')
                self.assertEqual(blocked.exception.report['code'], 'EDITOR3D_RECOVERY')
                result = reopened.discard_incomplete('interrupted-' + name, 0, expected_sha256=before['sha256'])
                retained = Path(result['retained_stage'])
                self.assertFalse(retained.is_relative_to(repo.root))
                self.assertTrue(retained.is_dir() and not retained.is_symlink())
                if name == 'link':
                    self.assertTrue((retained / 'native' / 'escape').is_symlink())
                if name == 'unreadable':
                    locked = retained / 'native' / 'unreadable'
                    self.assertEqual(locked.stat().st_mode & 0o777, 0)
                    locked.chmod(0o700)
                self.assertFalse(os.path.lexists(repo.root / 'revisions' / item['stage']))
                self.assertFalse(reopened.recovery())
                self.assertEqual(self.mesh_x(reopened.apply(0, self.move(8), 'after-discard')), 8)
                reopened.archive(self.root / (name + '.zip'))
        self.assertEqual((outside / 'keep.txt').read_bytes(), b'keep')

    def test_discard_reports_retained_over_entry_budget_stage(self):
        child = """import os, sys
from editor3d_repository import EditorRepository
def stop(source, destination, scene):
    destination.mkdir()
    for index in range(128):
        (destination / str(index)).touch()
    os._exit(41)
EditorRepository(sys.argv[1]).transact_native(0, 'many', {}, stop)
"""
        repo = EditorRepository.create(self.source, self.root / 'bounded', limits={'max_files': 32})
        exited = subprocess.run([sys.executable, '-B', '-c', child, str(repo.root)],
                                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts')),
                                capture_output=True, timeout=20)
        self.assertEqual(exited.returncode, 41)
        reopened = EditorRepository(repo.root)
        result = reopened.discard_incomplete('many', 0)
        retained = Path(result['retained_stage'])
        self.assertFalse(retained.is_relative_to(repo.root))
        self.assertEqual(len(list((retained / 'native').iterdir())), 128)
        self.assertFalse(reopened.recovery())
        reopened.archive(self.root / 'bounded.zip')

    @unittest.skipUnless(sys.platform == 'linux', 'Exercises the Linux pathname limit using directory descriptors.')
    def test_discard_retains_interrupted_stage_with_overlong_nested_path(self):
        component = 'd' * 250
        depth = 17

        @contextmanager
        def deepest_directory(root, *, create=False):
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for _ in range(depth):
                    if create:
                        os.mkdir(component, dir_fd=fd)
                    child = os.open(component, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                    os.close(fd)
                    fd = child
                yield fd
            finally:
                os.close(fd)

        def interrupt(source, destination, scene):
            destination.mkdir()
            with deepest_directory(destination, create=True) as fd:
                with open('payload.txt', 'wb', opener=lambda path, flags: os.open(path, flags, dir_fd=fd)) as payload:
                    payload.write(b'native builder payload')
            raise SystemExit

        before = self.repo.snapshot()
        with self.assertRaises(SystemExit):
            self.repo.transact_native(0, 'long-path', {}, interrupt)
        reopened = EditorRepository(self.repo.root)
        item, = reopened.recovery()
        stage = reopened.root / 'revisions' / item['stage']

        result = reopened.discard_incomplete('long-path', 0, expected_sha256=before['sha256'])
        retained = Path(result['retained_stage'])
        self.assertEqual(retained.parent, reopened.root.parent)
        self.assertFalse(stage.exists())
        with deepest_directory(retained / 'native') as fd:
            with open('payload.txt', 'rb', opener=lambda path, flags: os.open(path, flags, dir_fd=fd)) as payload:
                self.assertEqual(payload.read(), b'native builder payload')
        self.assertFalse(reopened.recovery())
        self.assertEqual(reopened.snapshot(), before)
        saved = reopened.apply(0, self.move(8), 'after-long-path')
        self.assertEqual(self.mesh_x(saved), 8)
        archive = self.root / 'after-long-path.zip'
        reopened.archive(archive)
        self.assertEqual(EditorRepository.restore_archive(archive, self.root / 'restored').snapshot(), saved)

    def test_discard_distinguishes_windows_path_length_from_other_scan_errors(self):
        import editor3d_repository as module

        def interrupt(source, destination, scene):
            raise SystemExit

        with self.assertRaises(SystemExit):
            self.repo.transact_native(0, 'interrupted', {}, interrupt)
        item, = self.repo.recovery()
        stage = self.repo.root / 'revisions' / item['stage']
        scan = module._scan
        error = OSError(errno.ENOENT, 'Missing path')

        def scan_with_error(root, limits, **kwargs):
            if root == stage:
                raise error
            return scan(root, limits, **kwargs)

        with patch.object(module, '_scan', side_effect=scan_with_error):
            with self.assertRaises(RigError) as refused:
                self.repo.discard_incomplete('interrupted', 0)
            self.assertEqual(refused.exception.report['code'], 'EDITOR3D_FILE')
            self.assertTrue(stage.is_dir())
            self.assertEqual(self.repo.recovery(), [item])
            error.winerror = 206
            result = self.repo.discard_incomplete('interrupted', 0)

        self.assertTrue(Path(result['retained_stage']).is_dir())
        self.assertFalse(stage.exists())
        self.assertFalse(self.repo.recovery())

    def test_archive_receipt_has_a_separate_byte_allowance(self):
        import editor3d_repository as module

        payload = sum(record['bytes'] for record in self.repo._all_files().values())
        # Store a matching local ceiling in the fixture's metadata before measuring it.
        metadata = self.repo.root / 'repository.json'
        value = json.loads(metadata.read_bytes())
        while value['limits']['max_bytes'] != payload:
            value['limits']['max_bytes'] = payload
            module._write_metadata(metadata, value)
            payload = sum(record['bytes'] for record in self.repo._all_files().values())
        with patch.dict(module.DEFAULT_LIMITS, max_bytes=payload):
            repo = EditorRepository(self.repo.root)
            archive = self.root / 'exact.zip'
            repo.archive(archive)
            self.assertEqual(EditorRepository.restore_archive(archive, self.root / 'exact').snapshot(),
                             repo.snapshot())

    def test_restored_repository_obeys_configured_retention_limits(self):
        import editor3d_repository as module

        archive = self.root / 'saved.zip'
        self.repo.archive(archive)
        files = self.repo._all_files()
        validated = module._validated_limits
        for key, maximum in (('max_files', len(files) - 1),
                             ('max_bytes', sum(record['bytes'] for record in files.values()) - 1)):
            with self.subTest(key=key):
                destination = self.root / key
                with patch.object(module, '_validated_limits',
                                  side_effect=lambda values: dict(validated(values), **{key: maximum})):
                    with self.assertRaises(RigError):
                        EditorRepository.restore_archive(archive, destination)
                self.assertFalse(destination.exists())

    def test_export_checks_selected_scene_of_every_native_revision(self):
        import editor3d_repository as module

        self.repo.apply(0, self.move(), 'move')
        load = module.load_project
        initial = self.repo.snapshot(0)
        portable = self.root / 'portable.zip'
        self.repo.archive(portable)

        def load_native(path):
            bundle = load(path)
            if path.parent.name == '00000000':
                bundle['documents'][initial['scene_path']]['kind'] = 'scene3d-project'
            return bundle

        with patch.object(module, 'load_project', side_effect=load_native):
            for operation, destination in ((self.repo.archive, self.root / 'selected.zip'),
                                           (self.repo.save_as, self.root / 'selected'),
                                           (lambda dest: EditorRepository.restore_archive(portable, dest),
                                            self.root / 'selected-restore')):
                with self.subTest(operation=operation.__name__):
                    with self.assertRaises(RigError) as refused:
                        operation(destination)
                    self.assertEqual(refused.exception.report['code'], 'EDITOR3D_SCENE')
                    self.assertFalse(destination.exists())

    def test_trusted_adapter_must_not_publish_uninventoried_output(self):
        from editor3d_repository import _copy_closure

        before = self.repo.snapshot()

        def build(source, destination, scene):
            _copy_closure(source, destination, self.repo.limits)
            return scene

        for extra in ('native/not-a-native-dependency.txt', 'import.log', 'logs/import.log'):
            with self.subTest(extra=extra):
                def with_log(source, destination, scene):
                    build(source, destination, scene)
                    log = destination.parent / extra
                    log.parent.mkdir(exist_ok=True)
                    log.write_text('unexpected')
                    return scene

                with self.assertRaises(RigError) as refused:
                    self.repo.transact_native(0, 'extra-file', {}, with_log)
                self.assertEqual(refused.exception.report['code'], 'EDITOR3D_HASH')
                self.assertEqual(self.repo.snapshot(), before)
                self.assertEqual(self.repo.recovery(), [])

        saved = self.repo.transact_native(0, 'extra-file', {}, build)
        self.assertEqual(saved['revision'], 1)
        archive = self.root / 'retry.zip'
        self.repo.archive(archive)
        self.assertEqual(EditorRepository.restore_archive(archive, self.root / 'retry').snapshot(), saved)

    def test_racing_restore_destination_is_not_overwritten(self):
        import editor3d_repository as module
        self.repo.archive(self.root/'race.zip');destination=self.root/'racer'
        real=module._rename_no_replace
        def race(stage,target):
            target.mkdir();(target/'mine').write_bytes(b'preserve')
            return real(stage,target)
        with patch.object(module,'_rename_no_replace',side_effect=race),self.assertRaises(RigError):
            EditorRepository.restore_archive(self.root/'race.zip',destination)
        self.assertEqual((destination/'mine').read_bytes(),b'preserve')

    def test_actual_process_exit_leaves_inspectable_incomplete_attempt(self):
        script="""import os,sys
from editor3d_repository import EditorRepository,_copy_closure
r=EditorRepository(sys.argv[1])
def crash(source,destination,scene):
 _copy_closure(source,destination,r.limits)
 os._exit(17)
r.transact_native(0,'crashed',{},crash)
"""
        result=subprocess.run([sys.executable,'-c',script,str(self.repo.root)],
            env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'scripts')},timeout=15)
        self.assertEqual(result.returncode,17)
        reopened=EditorRepository(self.repo.root)
        report=reopened.recovery();self.assertEqual(report[0]['status'],'building')
        self.assertEqual(reopened.snapshot()['revision'],0)
        with self.assertRaises(RigError):reopened.apply(0,self.move(),'while-interrupted')
        with self.assertRaisesRegex(RigError, 'interrupted transactions'):
            reopened.archive(self.root / 'unfinished.zip')
        result=reopened.discard_incomplete('crashed',0)
        self.assertTrue(result['discarded']);self.assertFalse(reopened.recovery())
        self.assertEqual(len(list((reopened.root/'failed').glob('*.json'))),1)
        failure_dir = reopened.root / 'failed'
        original, = failure_dir.glob('*.json')
        original_bytes = original.read_bytes()
        first_stage = reopened.root / 'revisions' / report[0]['stage']
        self.assertFalse(first_stage.exists())
        retry = subprocess.run([sys.executable, '-c', script, str(reopened.root)],
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')}, timeout=15)
        self.assertEqual(retry.returncode, 17)
        item, = reopened.recovery()
        second_stage = reopened.root / 'revisions' / item['stage']
        self.assertTrue(second_stage.is_dir())
        self.assertNotEqual(first_stage, second_stage)
        journal, = (reopened.root / 'journal').glob('*.json')
        retry_bytes = journal.read_bytes()
        reopened.discard_incomplete('crashed', 0)
        self.assertFalse(reopened.recovery())
        self.assertFalse(second_stage.exists())
        self.assertEqual(original.read_bytes(), original_bytes)
        remaining, = set(failure_dir.glob('*.json')) - {original}
        self.assertEqual(remaining.read_bytes(), retry_bytes)
        self.assertEqual(reopened.apply(0,self.move(),'after-recovery')['revision'],1)

    def _build_hybrid_source(self, destination):
        from production_contracts import load_project as load_legacy_project
        from production_fixture import build_fixture_project
        from scene3d_contracts import canonical_bytes

        bundle = build_example(destination)
        legacy_root = destination / 'legacy'
        build_fixture_project(legacy_root)
        legacy = load_legacy_project(legacy_root)
        legacy_payload = (legacy_root / 'project.json').read_bytes()
        project = deepcopy(bundle['project'])
        reference = dict(id=legacy['project']['id'], version=legacy['project']['version'], kind='project',
                         path='legacy/project.json', sha256=hashlib.sha256(legacy_payload).hexdigest())
        project['linked_2d_project'] = reference
        project['dependency_lock'].append(reference)
        project['budgets'].update(max_files=512, max_bytes=64 * 1024 * 1024)
        (destination / 'project.json').write_bytes(canonical_bytes(project))
        expected_legacy = {p.relative_to(legacy_root).as_posix(): p.read_bytes()
                           for p in legacy_root.rglob('*') if p.is_file()}
        return expected_legacy, legacy

    def test_hybrid_project_captures_edits_and_restores_complete_legacy_closure(self):
        from production_contracts import load_project as load_legacy_project

        hybrid_source = self.root / 'hybrid-source'
        expected_legacy, original_legacy = self._build_hybrid_source(hybrid_source)
        source_before = sorted(p.relative_to(hybrid_source).as_posix() for p in hybrid_source.rglob('*'))

        repo = EditorRepository.create(hybrid_source, self.root / 'hybrid-repo')
        self.assertEqual(sorted(p.relative_to(hybrid_source).as_posix() for p in hybrid_source.rglob('*')),
                         source_before)
        initial = repo.snapshot()
        for rel, payload in expected_legacy.items():
            full = 'legacy/' + rel
            self.assertIn(full, initial['inventory'])
            self.assertEqual(repo.read_file(full, initial['sha256']), payload)

        edited = repo.apply(0, self.move(8), 'hybrid-move', expected_sha256=initial['sha256'])
        self.assertEqual(self.mesh_x(edited), 8)
        self.assertEqual(set(p.relative_to(repo.root / 'revisions/00000000/native').as_posix()
                             for p in (repo.root / 'revisions/00000000/native').rglob('*') if p.is_file()),
                         set(initial['inventory']))
        for rel, payload in expected_legacy.items():
            self.assertEqual(repo.read_file('legacy/' + rel, edited['sha256']), payload)

        undone = repo.undo(1, 'hybrid-undo', expected_sha256=edited['sha256'])
        self.assertEqual(self.mesh_x(undone), 2)
        redone = repo.redo(2, 'hybrid-redo', expected_sha256=undone['sha256'])
        self.assertEqual(self.mesh_x(redone), 8)

        cloned = repo.save_as(self.root / 'hybrid-copy')
        self.assertEqual(cloned.snapshot(), repo.snapshot())
        self.assertEqual(cloned.history(), repo.history())

        archive = self.root / 'hybrid.zip'
        repo.archive(archive)
        restored = EditorRepository.restore_archive(archive, self.root / 'hybrid-restored')
        self.assertEqual(restored.snapshot(), repo.snapshot())
        self.assertEqual(restored.history(), repo.history())
        native = restored.native_snapshot(redone['revision'], redone['sha256'])
        restored_legacy = load_legacy_project(native['root'] / 'legacy')
        self.assertEqual(restored_legacy['project'], original_legacy['project'])
        for rel, payload in expected_legacy.items():
            self.assertEqual((native['root'] / 'legacy' / rel).read_bytes(), payload)

        after_restore = restored.apply(redone['revision'], self.move(11), 'after-restore',
                                       expected_sha256=redone['sha256'])
        self.assertEqual(self.mesh_x(after_restore), 11)
        self.assertEqual(self.mesh_x(restored.undo(after_restore['revision'], 'undo-after-restore')), 8)

        # Incomplete legacy sources must fail before publishing a repository.
        broken_source = self.root / 'broken-hybrid-source'
        self._build_hybrid_source(broken_source)
        (broken_source / 'legacy/cast.json').unlink()
        broken_dest = self.root / 'broken-hybrid-repo'
        with self.assertRaises(RigError) as refused:
            EditorRepository.create(broken_source, broken_dest)
        self.assertEqual(refused.exception.report['code'], 'EDITOR3D_LEGACY')
        self.assertFalse(broken_dest.exists())

        # An archive whose hybrid revision omits legacy files from its inventory must fail restore.
        single = EditorRepository.create(hybrid_source, self.root / 'single-hybrid')
        single_zip = self.root / 'single-hybrid.zip'
        single.archive(single_zip)
        with zipfile.ZipFile(single_zip) as zipped:
            members = {name: zipped.read(name) for name in zipped.namelist()}
        receipt = json.loads(members.pop('archive-receipt.json'))
        record_name = 'revisions/00000000/record.json'
        record = json.loads(members[record_name])
        stripped = [name for name in list(record['inventory'])
                    if name.startswith('legacy/') and name != 'legacy/project.json']
        self.assertTrue(stripped)
        for name in stripped:
            del record['inventory'][name]
            full = 'revisions/00000000/native/' + name
            del members[full]
            del receipt['files'][full]
        import editor3d_repository as module
        record['snapshot_sha256'] = module._digest(record['inventory'])
        members[record_name] = module._metadata_bytes(record)
        head = json.loads(members['HEAD.json'])
        head['sha256'] = record['snapshot_sha256']
        head['record_sha256'] = module._digest(record)
        members['HEAD.json'] = module._metadata_bytes(head)
        receipt['head'] = head
        for meta in (record_name, 'HEAD.json'):
            receipt['files'][meta] = dict(bytes=len(members[meta]),
                                          sha256=hashlib.sha256(members[meta]).hexdigest())
        members['archive-receipt.json'] = module._bytes(receipt)
        tampered = io.BytesIO()
        with zipfile.ZipFile(tampered, 'w') as out:
            for name, data in sorted(members.items()):
                module._write_member(out, name, data)
        tampered_dest = self.root / 'tampered-hybrid-restore'
        with self.assertRaises(RigError) as caught:
            EditorRepository.restore_archive(tampered, tampered_dest)
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_LEGACY')
        self.assertFalse(tampered_dest.exists())

    def test_recovery_rejects_record_scene_substitution_on_staged_and_installed_paths(self):
        import editor3d_repository as module

        for mode in ('installed', 'staged'):
            with self.subTest(mode=mode):
                repo = EditorRepository.create(self.source, self.root / f'scene-sub-{mode}')
                before = repo.snapshot()
                if mode == 'installed':
                    interruption = self.fail_head_once()
                else:
                    interruption = patch.object(module, '_rename_no_replace',
                                                side_effect=OSError('injected publication stop'))
                with interruption, self.assertRaises(RigError):
                    repo.apply(0, self.move(8), 'move-1', expected_sha256=before['sha256'])

                reopened = EditorRepository(repo.root)
                item, = reopened.recovery()
                self.assertTrue(item['can_recover'])
                head_path = repo.root / 'HEAD.json'
                head_bytes = head_path.read_bytes()
                journal_path, = (repo.root / 'journal').glob('*.json')
                journal_bytes = journal_path.read_bytes()
                if mode == 'installed':
                    record_path = repo.root / 'revisions/00000001/record.json'
                else:
                    record_path = repo.root / 'revisions' / item['stage'] / 'record.json'
                original_record_bytes = record_path.read_bytes()
                record = json.loads(original_record_bytes)
                self.assertNotEqual(record['scene_path'], 'example-scene.json')
                self.assertIn('example-scene.json', record['inventory'])

                substituted = dict(record, scene_path='example-scene.json')
                module._write_metadata(record_path, substituted)
                self.assertFalse(reopened.recovery()[0]['can_recover'])
                with self.assertRaises(RigError) as refused:
                    reopened.recover('move-1', 0, expected_sha256=before['sha256'])
                self.assertEqual(refused.exception.report['code'], 'EDITOR3D_HASH')
                self.assertEqual(head_path.read_bytes(), head_bytes)
                self.assertEqual(journal_path.read_bytes(), journal_bytes)
                if mode == 'staged':
                    self.assertFalse((repo.root / 'revisions/00000001').exists())
                with self.assertRaises(RigError) as retry_blocked:
                    reopened.apply(0, self.move(8), 'move-1', expected_sha256=before['sha256'])
                self.assertEqual(retry_blocked.exception.report['code'], 'EDITOR3D_RECOVERY')
                self.assertEqual(head_path.read_bytes(), head_bytes)

                # Removing record_sha256 from a verified/published journal must also be refused.
                record_path.write_bytes(original_record_bytes)
                without_digest = json.loads(journal_bytes)
                del without_digest['record_sha256']
                module._write_metadata(journal_path, without_digest)
                with self.assertRaises(RigError) as malformed:
                    reopened.recover('move-1', 0, expected_sha256=before['sha256'])
                self.assertEqual(malformed.exception.report['code'], 'EDITOR3D_RECOVERY')
                self.assertEqual(head_path.read_bytes(), head_bytes)

                journal_path.write_bytes(journal_bytes)
                self.assertTrue(reopened.recovery()[0]['can_recover'])
                recovered = reopened.recover('move-1', 0, expected_sha256=before['sha256'])
                self.assertEqual(self.mesh_x(recovered), 8)
                self.assertEqual(recovered['scene_path'], record['scene_path'])
                self.assertFalse(reopened.recovery())
                self.assertEqual(reopened.apply(0, self.move(8), 'move-1', expected_sha256=before['sha256']),
                                 recovered)


if __name__=='__main__':unittest.main()
