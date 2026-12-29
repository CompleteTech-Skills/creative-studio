"""Real pixel/closure archive roundtrip and hostile container tests."""
from contextlib import contextmanager, ExitStack, nullcontext
import errno
import hashlib
import os
from pathlib import Path
import stat
import struct
import zlib
import sys,json,tempfile,unittest,zipfile
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests')]
import render3d_archive as module
from render3d_archive import archive_render,restore_render
from render3d_contracts import Render3DError
from rig_errors import atomic_json,object_hash,sha256
import test_render3d_verify as fixtures


class DeliveryFixture(unittest.TestCase):
    def delivery(self,root):
        root = root.resolve()
        request,result,delivery,snapshot,backend=fixtures.ImageVerification().scene_result(root)
        from render3d_verify import verify_result
        report=verify_result(request,result,delivery,snapshot_root=snapshot,expected_backend=backend)
        atomic_json(delivery/'verification.json',report)
        atomic_json(delivery/'manifest.json',{'images':result['images']})
        def ref(name):
            p=delivery/name;return {'path':name,'sha256':sha256(p),'bytes':p.stat().st_size}
        result['manifest']=ref('manifest.json')
        result['verification']={'status':'passed','verifier':report['verifier'],'evidence':ref('verification.json')}
        atomic_json(delivery/'result.json',result)
        return request,delivery,snapshot


class ArchiveProvenance(DeliveryFixture):
    """Exercise verification metadata and publication without optional pixel decoders."""
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(fixtures.ImageVerification, 'png',
            lambda _, path: path.write_bytes(b'synthetic frame')))
        self.enterContext(patch('render3d_verify._png', return_value={
            'channels': {name: {'minimum': 0, 'maximum': 1} for name in 'RGBA'}}))
        self.request, self.delivery_root, self.snapshot = self.delivery(self.root)
        self.result_path = self.delivery_root/'result.json'
        self.result = json.loads(self.result_path.read_bytes())
        self.evidence = self.delivery_root/'verification.json'
        self.archive = self.root/'film.zip'

    def archive_delivery(self):
        archive_render(self.delivery_root, self.archive, request=self.request, snapshot_root=self.snapshot)

    def assert_private_error(self, marker, operation, *, category='invalid-input'):
        with self.assertRaises(Render3DError) as caught:
            operation()
        error = caught.exception
        self.assertNotIn(marker, json.dumps(error.report))
        self.assertNotIn(marker, str(error))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        self.assertTrue(error.__suppress_context__)
        self.assertEqual(error.report['category'], category)
        return error.report

    def test_private_missing_archive_and_source_paths(self):
        missing = self.root / 'private-folder' / 'private-file.zip'
        for operation in (archive_render, restore_render):
            with self.subTest(operation=operation):
                self.assert_private_error('private-', lambda: operation(missing, self.archive),
                                          category='missing-asset')
                self.assertFalse(self.archive.exists())

    def test_private_storage_and_zip_errors(self):
        marker = 'private-detail'
        self.archive.write_bytes(b'zip')
        destination = self.root / 'restored'
        for error, category in ((OSError(errno.ENOSPC, marker), 'storage-exhaustion'),
                                (zipfile.BadZipFile(marker), 'invalid-input')):
            with self.subTest(error=error), patch.object(module, '_preflight_archive', side_effect=error):
                self.assert_private_error(marker, lambda: restore_render(self.archive, destination),
                                          category=category)
                self.assertFalse(destination.exists())

    def assert_payload_write_errors(self, operation, destination):
        marker = 'private-write-detail'
        copy_payload = module._copy_payload
        cases = [(errno.ENOSPC, 'storage-exhaustion', 'Archive storage is exhausted.'),
                 (errno.EIO, 'invalid-input', 'Archive document or payload is invalid.')]
        if hasattr(errno, 'EDQUOT'):
            cases.append((errno.EDQUOT, 'storage-exhaustion', 'Archive storage is exhausted.'))

        def fail_write(root, output, *args, **kwargs):
            with patch.object(output, 'write', side_effect=OSError(number, marker)):
                copy_payload(root, output, *args, **kwargs)

        for number, category, message in cases:
            with self.subTest(errno=number), patch.object(module, '_copy_payload', fail_write):
                report = self.assert_private_error(marker, operation, category=category)
                self.assertEqual(report['message'], message)
                self.assertFalse(destination.exists())

    def test_private_archive_payload_write_errors(self):
        self.assert_payload_write_errors(self.archive_delivery, self.archive)

    @unittest.skipUnless(os.name == 'posix', 'POSIX copies verified files into the destination stage')
    def test_private_restore_payload_write_errors(self):
        self.archive_delivery()
        destination = self.root / 'restored'
        self.assert_payload_write_errors(lambda: restore_render(self.archive, destination), destination)

    def test_private_supplied_request(self):
        marker = 'private-request!'
        self.request['id'] = marker
        self.assert_private_error(marker, self.archive_delivery)
        self.assertFalse(self.archive.exists())

    def test_private_document_in_delivery_and_zip(self):
        marker = 'private-result!'
        self.result['status'] = marker
        atomic_json(self.result_path, self.result)
        with self.subTest(operation='create'):
            self.assert_private_error(marker, self.archive_delivery)
            self.assertFalse(self.archive.exists())
        with patch.object(module, 'verify_delivery'):
            self.archive_delivery()
        destination = self.root / 'restored'
        self.assert_private_error(marker, lambda: restore_render(self.archive, destination))
        self.assertFalse(destination.exists())

    def test_private_member_and_reference_names(self):
        marker = 'private-log'
        for name in (marker + '?.txt', marker + '.txt'):
            with self.subTest(name=name):
                self.result['logs'] = [dict(self.result['manifest'], path=name)]
                atomic_json(self.result_path, self.result)
                self.assert_private_error(marker, self.archive_delivery)
                self.assertFalse(self.archive.exists())

    def test_private_inventory_keys_and_zip_names(self):
        marker = 'private-member'
        destination = self.root / 'restored'
        for name in ('inventory.json', 'payload/' + marker + '?'):
            with self.subTest(name=name):
                with zipfile.ZipFile(self.archive, 'w') as archive:
                    archive.writestr('inventory.json', '{"private-member":1,"private-member":2}')
                    if name != 'inventory.json':
                        archive.writestr(name, b'')
                self.assert_private_error(marker, lambda: restore_render(self.archive, destination))
                self.assertFalse(destination.exists())

    def test_snapshot_alias_check_does_not_expand_every_path_prefix(self):
        # Snapshot validation runs before its records can be compared to the
        # archive. Even a nonexistent deeply nested path must be cheap to check.
        from render3d_contracts import snapshot_hash, validate
        from unittest.mock import Mock
        import unicodedata
        document = json.loads((self.snapshot / 'snapshot.json').read_bytes())
        first = document['files'][0]
        deep = 'a/' * 400 + 'file'
        document.update(files=[dict(first, path=deep)], entrypoint=deep, total_bytes=first['bytes'])
        document['snapshot_sha256'] = snapshot_hash(document)
        normalizer = Mock(wraps=unicodedata.normalize)
        with patch('render3d_contracts.unicodedata', normalize=normalizer):
            validate(document, 'RenderSnapshot')
        self.assertLessEqual(sum(len(call.args[1]) for call in normalizer.call_args_list), 2 * len(deep))
        for other in ('A/other', 'a', 'a/a/A/other'):
            with self.subTest(other=other):
                document['files'] = sorted([dict(first, path=path) for path in (deep, other)],
                                           key=lambda item: item['path'])
                document['total_bytes'] = 2 * first['bytes']
                document['snapshot_sha256'] = snapshot_hash(document)
                with self.assertRaisesRegex(Render3DError, 'Snapshot paths alias'):
                    validate(document, 'RenderSnapshot')

    def test_source_image_linked_after_inventory_is_rejected_on_copy(self):
        frame = self.delivery_root / self.result['images'][0]['file']['path']
        scan = module._inventory

        def link_after_scan(source, *args, **kwargs):
            records = scan(source, *args, **kwargs)
            if source == self.delivery_root:
                os.link(frame, self.root / 'linked-frame')
            return records

        with patch.object(module, '_inventory', link_after_scan):
            with self.assertRaisesRegex(Render3DError, 'independently materialized'):
                self.archive_delivery()
        self.assertFalse(self.archive.exists())

    def test_replaced_parent_is_rejected_before_creating_descendants(self):
        self.archive_delivery()
        pin = module._pin_parent
        for operation in (archive_render, restore_render):
            parent = self.root / operation.__name__
            parent.mkdir()

            def replace(path):
                if path == parent:
                    parent.rename(self.root / (parent.name + '-old'))
                    parent.mkdir()
                return pin(path)

            source = self.delivery_root if operation is archive_render else self.archive
            with self.subTest(operation=operation), patch.object(module, '_pin_parent', replace):
                with self.assertRaisesRegex(Render3DError, 'Destination parent changed'):
                    operation(source, parent / 'new' / 'delivery')
                self.assertFalse((parent / 'new').exists())

    def test_creation_checks_materialization_before_copying_images(self):
        first, second = (self.delivery_root / item['file']['path'] for item in self.result['images'])
        self.assertEqual(first.read_bytes(), second.read_bytes())
        second.unlink()
        os.link(first, second)
        with self.assertRaisesRegex(Render3DError, 'independently materialized'):
            self.archive_delivery()
        self.assertFalse(self.archive.exists())
        second.unlink()
        second.write_bytes(first.read_bytes())
        self.archive_delivery()

    def test_empty_directory_cannot_be_replaced_by_supplied_request(self):
        for spelling in ('request.json', 'Request.json'):
            existing = self.delivery_root / spelling
            existing.mkdir()
            with self.subTest(spelling=spelling), self.assertRaisesRegex(Render3DError, 'request.json'):
                self.archive_delivery()
            self.assertFalse(self.archive.exists())
            existing.rmdir()

    @unittest.skipUnless(os.name == 'posix', 'POSIX verification workspace')
    def test_verification_workspace_cannot_be_inside_a_source(self):
        for source in (self.delivery_root, self.snapshot):
            source.chmod(0o700)
            with self.subTest(source=source.name), patch.object(tempfile, 'gettempdir', return_value=str(source)):
                with patch.object(tempfile, 'TemporaryDirectory', side_effect=AssertionError('staged in input')):
                    with self.assertRaisesRegex(Render3DError, 'inside either source tree'):
                        self.archive_delivery()
            self.assertFalse(self.archive.exists())

    @unittest.skipUnless(os.name == 'posix', 'POSIX no-follow parent walk')
    def test_linked_ancestors_are_refused_before_read_or_parent_creation(self):
        self.archive_delivery()
        alias = self.root / 'alias'
        alias.symlink_to(self.root, target_is_directory=True)
        for operation in (
            lambda: archive_render(alias / self.delivery_root.name, self.root / 'linked.zip',
                                   request=self.request, snapshot_root=self.snapshot),
            lambda: archive_render(self.delivery_root, self.root / 'snapshot-link.zip',
                                   request=self.request, snapshot_root=alias / self.snapshot.name),
            lambda: restore_render(alias / self.archive.name, self.root / 'restore'),
            lambda: archive_render(self.delivery_root, alias / 'new' / 'film.zip',
                                   request=self.request, snapshot_root=self.snapshot),
            lambda: restore_render(self.archive, alias / 'new' / 'restore'),
        ):
            with self.subTest(operation=operation), self.assertRaises(Render3DError):
                operation()
        for name in ('linked.zip', 'snapshot-link.zip', 'restore', 'new'):
            self.assertFalse((self.root / name).exists())

    def test_new_destination_parents_and_invalid_leaf(self):
        self.archive = self.root / 'archives' / 'film' / 'new.zip'
        self.archive_delivery()
        destination = self.root / 'output' / 'film' / 'restored'
        self.assertEqual(restore_render(self.archive, destination)['decoded_images'], 2)
        for operation in (archive_render, restore_render):
            parent = self.root / operation.__name__
            source = self.delivery_root if operation is archive_render else self.archive
            with self.subTest(operation=operation), self.assertRaises(Render3DError):
                operation(source, parent / 'bad\x00name')
            self.assertFalse(parent.exists())

    def test_historical_image_totals_and_declarations_cannot_contradict_result(self):
        original = json.loads(self.evidence.read_bytes())
        for key, wrong in (('decoded_frames', 1), ('decoded_images', 2.0), ('output_bytes', 0),
                           ('format', 'exr'), ('bit_depth', 16), ('resolution', [1, 1])):
            report = json.loads(json.dumps(original))
            target = report if key in report else report['images'][0]
            target[key] = wrong
            self.replace_evidence(report)
            self.archive = self.root / (key + '.zip')
            with self.subTest(field=key, operation='archive'), self.assertRaisesRegex(
                    Render3DError, 'verification image inventory differs'):
                self.archive_delivery()
            self.assertFalse(self.archive.exists())
            with patch.object(module, 'verify_delivery'):
                self.archive_delivery()
            with self.subTest(field=key, operation='restore'), self.assertRaisesRegex(
                    Render3DError, 'verification image inventory differs'):
                restore_render(self.archive, self.root / 'restored')
            self.assertFalse((self.root / 'restored').exists())

    def test_single_misspelling_cannot_use_case_insensitive_lookup(self):
        # Keep canonical files readable on every host, as on a case-insensitive
        # volume, but return only the alternate spelling in each inventory.
        self.result['logs'] = [dict(self.result['manifest'], path='run.log')]
        (self.delivery_root/'run.log').write_bytes((self.delivery_root/'manifest.json').read_bytes())
        atomic_json(self.result_path, self.result)
        self.archive_delivery()
        snapshot = json.loads((self.snapshot/'snapshot.json').read_bytes())
        paths = ['request.json', 'result.json', 'manifest.json', 'run.log',
                 'verification.json', self.result['images'][0]['file']['path'],
                 'snapshot/snapshot.json', 'snapshot/' + snapshot['entrypoint']]
        inventory, extract = module._inventory, module._extract_archive

        def misspell(records):
            return [dict(item, path=name.upper()) if item['path'] == name else item
                    for item in records]

        def scan(root, *args, **kwargs):
            records = inventory(root, *args, **kwargs)
            return records if root in (self.delivery_root, self.snapshot) else misspell(records)

        for name in paths:
            with self.subTest(path=name, operation='create'), patch.object(module, '_inventory', scan):
                target = self.root/'bad.zip'
                with self.assertRaisesRegex(Render3DError, 'exact inventory'):
                    archive_render(self.delivery_root, target, request=self.request, snapshot_root=self.snapshot)
                self.assertFalse(target.exists())
            with self.subTest(path=name, operation='restore'), patch.object(
                    module, '_extract_archive', lambda *args: misspell(extract(*args))):
                target = self.root/'bad'
                with self.assertRaisesRegex(Render3DError, 'exact inventory'):
                    restore_render(self.archive, target)
                self.assertFalse(target.exists())

    def test_unreferenced_passes_alias_fails_creation_and_restore(self):
        self.archive_delivery()
        name = 'PASSES/notes.txt'
        note = self.delivery_root / name
        note.parent.mkdir()
        note.write_bytes(b'notes')
        with self.subTest(operation='create'):
            target = self.root / 'bad.zip'
            with self.assertRaisesRegex(Render3DError, 'exact inventory'):
                archive_render(self.delivery_root, target, request=self.request, snapshot_root=self.snapshot)
            self.assertFalse(target.exists())

        # Keep the ZIP and its inventory consistent so only the spelling is wrong.
        forged = self.root / 'forged.zip'
        with zipfile.ZipFile(self.archive) as original, zipfile.ZipFile(forged, 'w') as archive:
            index = json.loads(original.read('inventory.json'))
            index['files'].append(dict(path=name, bytes=note.stat().st_size, sha256=sha256(note)))
            archive.writestr('inventory.json', json.dumps(index))
            for member in original.namelist():
                if member != 'inventory.json':
                    archive.writestr(member, original.read(member))
            archive.writestr('payload/' + name, note.read_bytes())
        with self.subTest(operation='restore'):
            target = self.root / 'restored'
            with self.assertRaisesRegex(Render3DError, 'exact inventory'):
                restore_render(forged, target)
            self.assertFalse(target.exists())

    def test_request_snapshot_reference_requires_exact_spelling(self):
        self.request['snapshot']['path'] = 'Snapshot.json'
        report = json.loads(self.evidence.read_bytes())
        report['request_sha256'] = self.result['request_sha256'] = object_hash(self.request)
        self.replace_evidence(report)
        with self.assertRaisesRegex(Render3DError, 'archived snapshot'):
            self.archive_delivery()
        self.assertFalse(self.archive.exists())
        with patch.object(module, 'verify_delivery'):
            self.archive_delivery()
        with self.assertRaisesRegex(Render3DError, 'archived snapshot'):
            restore_render(self.archive, self.root/'restored')
        self.assertFalse((self.root/'restored').exists())

    def test_windows_parent_release_failure_uses_handle_publication_state(self):
        payload = SimpleNamespace(published=False)
        receipt = {'decoded_frames': 2}

        def fail_release():
            payload.published = True
            raise OSError('parent release failed')

        with self.assertRaises(module.RenderPublicationCleanupError) as caught:
            with module._publication() as commit:
                commit(receipt, fail_release, payload)
        self.assertIs(caught.exception.receipt, receipt)
        self.assertEqual(str(caught.exception.__cause__), 'parent release failed')

    def test_archive_cleanup_failure_preserves_published_receipt(self):
        workspace = module._archive_workspace

        @contextmanager
        def fail_cleanup(parent, roots):
            with workspace(parent, roots) as path:
                yield path
            raise OSError('workspace cleanup failed')

        with patch.object(module, '_archive_workspace', fail_cleanup):
            with self.assertRaises(module.RenderPublicationCleanupError) as caught:
                self.archive_delivery()
        self.assertTrue(caught.exception.committed)
        self.assertIsInstance(caught.exception.__cause__, OSError)
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(caught.exception.receipt, dict(path=str(self.archive), sha256=sha256(self.archive),
                             bytes=self.archive.stat().st_size, files=len(archive.namelist()) - 1))

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory descriptor publication')
    def test_restore_close_failure_preserves_published_report(self):
        self.archive_delivery()
        destination = self.root/'restored'
        close = os.close

        def fail_close(fd):
            published = destination.exists() and os.path.samestat(os.fstat(fd), destination.stat())
            close(fd)
            if published:
                raise OSError('payload close failed')

        with patch.object(os, 'close', fail_close):
            with self.assertRaises(module.RenderPublicationCleanupError) as caught:
                restore_render(self.archive, destination)
        self.assertTrue(caught.exception.committed)
        self.assertEqual(str(caught.exception.__cause__), 'payload close failed')
        self.assertEqual(caught.exception.receipt['decoded_frames'], 2)
        self.assertEqual((destination/'result.json').read_bytes(), self.result_path.read_bytes())

    def test_changed_result_backend_fails_creation_and_restore(self):
        self.result['backend']['device'] = 'different-device'
        atomic_json(self.result_path, self.result)
        with self.assertRaises(Render3DError) as caught:
            self.archive_delivery()
        self.assertEqual(caught.exception.report['category'], 'verification-failed')
        self.assertFalse(self.archive.exists())

        # Model an older writer that only checked the evidence file hash.
        with patch('render3d_archive.verify_delivery'):
            self.archive_delivery()
        destination = self.root/'restored'
        with self.assertRaises(Render3DError) as caught:
            restore_render(self.archive, destination)
        self.assertEqual(caught.exception.report['category'], 'verification-failed')
        self.assertFalse(destination.exists())

    def replace_evidence(self, value):
        atomic_json(self.evidence, value)
        self.result['verification']['evidence'].update(
            sha256=sha256(self.evidence), bytes=self.evidence.stat().st_size)
        atomic_json(self.result_path, self.result)

    def test_evidence_must_retain_exact_bytes(self):
        self.evidence.write_bytes(self.evidence.read_bytes().replace(b'\n', b' '))
        with self.assertRaises(Render3DError) as caught:
            self.archive_delivery()
        self.assertEqual(caught.exception.report['category'], 'corrupt-output')
        self.assertFalse(self.archive.exists())

    def test_archive_rechecks_engine_even_when_older_evidence_agrees_with_result(self):
        report = json.loads(self.evidence.read_bytes())
        self.result['backend']['engine'] = 'eevee'
        report['backend'] = self.result['backend']
        self.replace_evidence(report)
        with self.assertRaisesRegex(Render3DError, 'engine differs from the requested engine'):
            self.archive_delivery()
        self.assertFalse(self.archive.exists())

        with patch('render3d_archive.verify_delivery'):
            self.archive_delivery()
        destination = self.root / 'restored'
        with self.assertRaisesRegex(Render3DError, 'engine differs from the requested engine'):
            restore_render(self.archive, destination)
        self.assertFalse(destination.exists())

    def test_rehashed_evidence_must_match_delivery(self):
        original = json.loads(self.evidence.read_bytes())
        for key, value in [('status', 'failed'), ('kind', 'other'), ('schema_version', True),
                           ('request_sha256', '0'*64), ('snapshot_sha256', '0'*64),
                           ('settings_sha256', '0'*64), ('verifier', dict(original['verifier'], platform='other'))]:
            with self.subTest(key=key):
                self.archive = self.root/(key+'.zip')
                self.replace_evidence({**original, key: value})
                with self.assertRaises(Render3DError) as caught:
                    self.archive_delivery()
                self.assertEqual(caught.exception.report['category'], 'verification-failed')
                self.assertFalse(self.archive.exists())

    def test_prior_verifier_is_preserved_across_platforms(self):
        prior = json.loads(self.evidence.read_bytes())
        prior['verifier']['platform'] = 'original-worker'
        prior['images'].reverse()
        self.result['verification']['verifier'] = prior['verifier']
        self.replace_evidence(prior)
        self.archive_delivery()
        destination = self.root/'restored'
        fresh = restore_render(self.archive, destination)
        self.assertNotEqual(fresh['verifier'], prior['verifier'])
        self.assertEqual((destination/'verification.json').read_bytes(), self.evidence.read_bytes())

    def test_historical_report_cannot_attest_to_different_frame_bytes(self):
        reference = self.result['images'][0]['file']
        frame = self.delivery_root / reference['path']
        frame.write_bytes(b'Synthetic frame')
        self.assertEqual(reference['bytes'], frame.stat().st_size)
        reference['sha256'] = sha256(frame)
        atomic_json(self.result_path, self.result)
        with self.subTest(operation='archive'):
            with self.assertRaisesRegex(Render3DError, 'verification image inventory differs'):
                self.archive_delivery()
            self.assertFalse(self.archive.exists())

        self.archive = self.root / 'legacy.zip'
        with patch.object(module, 'verify_delivery'):
            self.archive_delivery()
        destination = self.root / 'restored'
        with self.subTest(operation='restore'):
            with self.assertRaisesRegex(Render3DError, 'verification image inventory differs'):
                restore_render(self.archive, destination)
            self.assertFalse(destination.exists())

    def test_historical_report_requires_exact_frame_pass_records(self):
        original = json.loads(self.evidence.read_bytes())
        first, second = original['images']
        for images in (None, [first], [first, first],
                       *[[dict(first, **{key: value}), second] for key, value in (
                           ('frame', False), ('pass_name', 'depth'), ('path', 'other.png'),
                           ('bytes', first['bytes'] + 1), ('bytes', float(first['bytes'])))]):
            with self.subTest(images=images):
                self.replace_evidence(dict(original, images=images))
                with self.assertRaisesRegex(Render3DError, 'verification image inventory differs'):
                    self.archive_delivery()
                self.assertFalse(self.archive.exists())

    def test_existing_request_must_match_the_supplied_canonical_identity(self):
        request_bytes = json.dumps(self.request, indent=2).encode() + b'\n\n'
        (self.delivery_root / 'request.json').write_bytes(request_bytes)
        different = dict(self.request, settings=dict(self.request['settings'], exposure=0.0))
        self.assertEqual(self.request, different)
        self.assertNotEqual(object_hash(self.request), object_hash(different))
        with self.assertRaisesRegex(Render3DError, 'Supplied request differs'):
            archive_render(self.delivery_root, self.archive, request=different, snapshot_root=self.snapshot)
        self.assertFalse(self.archive.exists())

        self.archive_delivery()
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(archive.read('payload/request.json'), request_bytes)

    @unittest.skipIf(os.name == 'nt', 'Windows reserves these names on the filesystem')
    def test_windows_device_paths_are_rejected_at_both_source_trees(self):
        cases = ((self.delivery_root, 'logs/COM¹.txt', 'Windows device path'),
                 (self.snapshot, 'lpt³/evidence', 'Windows device path'),
                 (self.delivery_root, 'logs/NUL .txt', 'nonportable'),
                 (self.snapshot, 'AuX  .data/evidence', 'nonportable'))
        for number, (root, relative, message) in enumerate(cases):
            entry = root / relative
            entry.parent.mkdir()
            entry.write_bytes(b'fixture')
            self.archive = self.root / f'device-{number}.zip'
            with self.subTest(path=relative):
                with self.assertRaisesRegex(Render3DError, message):
                    self.archive_delivery()
                self.assertFalse(self.archive.exists())
            entry.unlink()
            entry.parent.rmdir()

    def test_creation_limits_component_bytes_before_opening_source(self):
        # Simulate a name that NTFS can store but ext4 cannot.
        entry = SimpleNamespace(name='界' * 84 + '.log',
                                stat=lambda **_: SimpleNamespace(st_mode=stat.S_IFREG, st_size=0))

        @contextmanager
        def scan(directory):
            yield [entry]

        with patch.object(module, '_scan_directory', scan):
            with self.assertRaisesRegex(Render3DError, 'component'):
                self.archive_delivery()
        self.assertFalse(self.archive.exists())
        boundary = 'logs/' + '界' * 85
        self.assertEqual(module._archive_name(boundary), boundary)

    def test_separate_snapshot_cannot_replace_empty_directory(self):
        for number, name in enumerate(('snapshot', 'Snapshot')):
            self.archive = self.root / f'film-{number}.zip'
            directory = self.delivery_root / name
            directory.mkdir()
            with self.subTest(name=name):
                with self.assertRaisesRegex(Render3DError, 'already contains its snapshot'):
                    self.archive_delivery()
                self.assertFalse(self.archive.exists())
            directory.rmdir()

    @unittest.skipUnless(os.name == 'posix', 'POSIX permission bits')
    def test_publication_is_owner_only(self):
        destination = self.root / 'restored'
        previous = os.umask(0o022)
        try:
            self.archive_delivery()
            restore_render(self.archive, destination)
        finally:
            os.umask(previous)
        for path, mode in ((self.archive, 0o600), (destination, 0o700),
                           (destination / 'snapshot', 0o700), (destination / 'request.json', 0o600)):
            with self.subTest(path=path.name):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode)

    def test_reparse_points_are_rejected_at_both_source_roots(self):
        lstat = Path.lstat
        reparse = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        for source in (self.delivery_root, self.snapshot):
            with self.subTest(source=source.name), patch.object(
                    Path, 'lstat', lambda path: reparse if path == source else lstat(path)):
                with self.assertRaisesRegex(Render3DError, 'reparse point'):
                    self.archive_delivery()
            self.assertFalse(self.archive.exists())

    def test_reparse_directory_is_rejected_before_scanning_its_children(self):
        original = module._scan_directory
        reparse = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        for source in (self.delivery_root, self.snapshot):
            nested = source / 'linked'
            nested.mkdir()
            (nested / 'content').write_bytes(b'outside content')

            @contextmanager
            def scan(directory):
                self.assertNotEqual(directory, nested)
                with original(directory) as entries:
                    yield (SimpleNamespace(name=entry.name, stat=lambda **_: reparse)
                           if directory == source and entry.name == nested.name else entry
                           for entry in entries)

            with self.subTest(source=source.name), patch.object(module, '_scan_directory', side_effect=scan):
                with self.assertRaisesRegex(Render3DError, 'reparse point'):
                    self.archive_delivery()
            self.assertFalse(self.archive.exists())
            (nested / 'content').unlink()
            nested.rmdir()

    def test_destination_inside_either_input_tree_is_rejected_before_staging(self):
        for source in (self.delivery_root, self.snapshot):
            with self.subTest(source=source.name):
                parent = source / 'new'
                with self.assertRaisesRegex(Render3DError, 'inside either source tree'):
                    archive_render(self.delivery_root, parent / 'film.zip', request=self.request,
                                   snapshot_root=self.snapshot)
                self.assertFalse(parent.exists())

    def test_destination_ancestor_alias_is_rejected_before_mkdir(self):
        original_stat = Path.stat
        for source in (self.delivery_root, self.snapshot):
            alias = source.with_name(source.name.upper())
            # Use native case-insensitive lookup where available. Else simulate
            # the same directory identity without changing the resolved spelling.
            simulate = not alias.exists()

            def lookup(path, **kwargs):
                return original_stat(source if simulate and path == alias else path, **kwargs)

            with self.subTest(source=source.name), patch.object(Path, 'stat', lookup):
                parent = alias / 'new'
                with self.assertRaisesRegex(Render3DError, 'inside either source tree'):
                    archive_render(self.delivery_root, parent / 'film.zip', request=self.request,
                                   snapshot_root=self.snapshot)
                self.assertFalse(parent.exists())

    def test_published_identity_survives_immediate_move_and_replacement(self):
        output = module._archive_output
        moved = self.root / 'consumed.zip'

        @contextmanager
        def consume(parent, name):
            with output(parent, name) as candidate:
                yield candidate
            self.archive.rename(moved)
            self.archive.write_bytes(b'another file')

        with patch.object(module, '_archive_output', side_effect=consume):
            identity = archive_render(self.delivery_root, self.archive, request=self.request,
                                      snapshot_root=self.snapshot)
        self.assertEqual(identity['sha256'], sha256(moved))
        self.assertEqual(identity['bytes'], moved.stat().st_size)
        self.assertEqual(restore_render(moved, self.root / 'restored')['decoded_frames'], 2)

    def test_publication_uses_the_held_stage_and_destination_parent(self):
        self.archive_delivery()
        if os.name == 'nt':
            self.check_windows_publication_holds_both_directories_during_rename()
            return
        rename = module._rename_no_replace
        for kind in ('archive', 'restore'):
            with self.subTest(kind=kind):
                parent = self.root / kind
                parent.mkdir()
                moved_parent = self.root / (kind + '-moved')
                destination = parent / ('delivery.zip' if kind == 'archive' else 'delivery')

                def replace_names(source, target, **descriptors):
                    wrapper, = parent.glob(f'.render-{kind}-*')
                    parent.rename(moved_parent)
                    parent.mkdir()
                    decoy = parent / wrapper.name
                    decoy.mkdir()
                    if kind == 'archive':
                        (decoy / 'archive.zip').write_bytes(b'unrelated file')
                    else:
                        (decoy / 'payload').mkdir()
                    original = moved_parent / wrapper.name
                    original.rename(moved_parent / 'original-stage')
                    original.mkdir()
                    (original / 'sentinel').write_bytes(b'keep')
                    return rename(source, target, **descriptors)

                with patch.object(module, '_rename_no_replace', side_effect=replace_names):
                    if kind == 'archive':
                        receipt = archive_render(self.delivery_root, destination, request=self.request,
                                                 snapshot_root=self.snapshot)
                    else:
                        receipt = restore_render(self.archive, destination)
                published = moved_parent / destination.name
                self.assertFalse(destination.exists())
                decoy, = parent.glob(f'.render-{kind}-*')
                replacement, = moved_parent.glob(f'.render-{kind}-*')
                self.assertEqual((replacement / 'sentinel').read_bytes(), b'keep')
                if kind == 'archive':
                    self.assertEqual((decoy / 'archive.zip').read_bytes(), b'unrelated file')
                    self.assertEqual(receipt['sha256'], sha256(published))
                    with zipfile.ZipFile(published) as archive:
                        self.assertEqual(archive.read('payload/result.json'), self.result_path.read_bytes())
                else:
                    self.assertTrue((decoy / 'payload').is_dir())
                    self.assertEqual(receipt['decoded_frames'], 2)
                    self.assertEqual((published / 'result.json').read_bytes(), self.result_path.read_bytes())

    def check_windows_publication_holds_both_directories_during_rename(self):
        import atomic_windows
        for kind in ('archive', 'restore'):
            with self.subTest(kind=kind):
                parent = self.root / kind
                parent.mkdir()
                destination = parent / ('delivery.zip' if kind == 'archive' else 'delivery')
                rename = atomic_windows._rename_handle

                def try_move(handle, target):
                    prefix = '.file-' if kind == 'archive' else '.render-restore-'
                    wrapper, = parent.glob(f'{prefix}*')
                    with self.assertRaises(OSError):
                        wrapper.rename(parent / 'moved-stage')
                    with self.assertRaises(OSError):
                        parent.rename(self.root / 'moved-parent')
                    return rename(handle, target)

                with patch.object(atomic_windows, '_rename_handle', side_effect=try_move) as publish:
                    if kind == 'archive':
                        receipt = archive_render(self.delivery_root, destination, request=self.request,
                                                 snapshot_root=self.snapshot)
                        self.assertEqual(receipt['sha256'], sha256(destination))
                    else:
                        self.assertEqual(restore_render(self.archive, destination)['decoded_frames'], 2)
                publish.assert_called_once()

    def test_windows_capture_rejects_redirected_zip_handle(self):
        self.archive_delivery()
        other = self.root / 'other.zip'
        self.archive.rename(other)
        self.archive.write_bytes(b'original')
        destination = self.root / 'restored'
        replacement = self.enterContext(other.open('rb', buffering=0))
        capture, native_open = module._capture_archive, os.open
        redirected = []

        def redirect(path, flags, *args, **kwargs):
            # Model a leaf symlink substituted just for the open call. The
            # name looks ordinary both before and after the redirected open.
            if path == self.archive:
                redirected.append(path)
                return os.dup(replacement.fileno())
            return native_open(path, flags, *args, **kwargs)

        @contextmanager
        def windows_capture(path):
            with ExitStack() as stack:
                if os.name != 'nt':
                    # Exercise Windows reader selection without Windows APIs.
                    stack.enter_context(patch.object(module, 'os', SimpleNamespace(name='nt', fstat=os.fstat)))
                    pin = nullcontext(SimpleNamespace(path=path.parent))
                    stack.enter_context(patch.object(module, '_pin_parent', return_value=pin))
                stack.enter_context(patch.object(os, 'open', redirect))
                with capture(path) as stream:
                    stack.close()
                    yield stream

        with patch.object(module, '_capture_archive', windows_capture), \
                patch.object(module, '_preflight_archive', wraps=module._preflight_archive) as preflight:
            with self.assertRaises(Render3DError):
                restore_render(self.archive, destination)
            self.assertEqual(redirected, [self.archive])
            self.assertEqual(replacement.tell(), 0)
            preflight.assert_not_called()
        self.assertFalse(destination.exists())

    def test_restore_parses_the_same_bytes_that_passed_preflight(self):
        self.archive_delivery()
        preflight = module._preflight_archive

        def rewrite_after_preflight(stream):
            offset = preflight(stream)
            with self.archive.open('r+b') as original:
                original.seek(-22, 2)
                original.write(b'bad!')
            return offset

        destination = self.root / 'restored'
        with patch.object(module, '_preflight_archive', side_effect=rewrite_after_preflight):
            report = restore_render(self.archive, destination)
        self.assertEqual(report['decoded_frames'], 2)
        self.assertEqual((destination / 'result.json').read_bytes(), self.result_path.read_bytes())

    def test_zip64_roundtrip_with_unicode_member(self):
        name = '\u00e9vidence.txt'
        (self.delivery_root / name).write_bytes(b'ZIP64 fixture')
        with patch('zipfile.ZIP64_LIMIT', 128):
            self.archive_delivery()
        destination = self.root / 'restored'
        self.assertEqual(restore_render(self.archive, destination)['decoded_frames'], 2)
        self.assertEqual((destination / name).read_bytes(), b'ZIP64 fixture')


class ArchiveMemberAdmission(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.archive = self.root / 'data.zip'
        self.destination = self.root / 'restored'
        self.payload = b'payload bytes'
        self.member = 'payload/frame'
        self.inventory = 'inventory.json'
        self.files = [dict(path='frame', bytes=len(self.payload),
                           sha256=hashlib.sha256(self.payload).hexdigest())]

    def make_archive(self, *, altered=None, mode=None, compression=zipfile.ZIP_STORED, extra=()):
        index = json.dumps(dict(schema_version=1, kind='render3d-archive', files=self.files)).encode()
        with zipfile.ZipFile(self.archive, 'w') as archive:
            for name, data in [(self.inventory, index), (self.member, self.payload), *extra]:
                info = zipfile.ZipInfo(name)
                if name == altered:
                    info.compress_type = compression
                    if mode is not None:
                        info.external_attr = mode
                archive.writestr(info, data)

    def patch_headers(self, name, *, central_field=None, local_field=None, name_suffix=b''):
        with zipfile.ZipFile(self.archive) as archive:
            central, local = archive.start_dir, archive.getinfo(name).header_offset
            names = [info.filename for info in archive.infolist()]
        data = self.archive.read_bytes()
        for _ in range(names.index(name)):
            central += 46 + sum(struct.unpack_from('<HHH', data, central + 28))
        if name_suffix:
            # Modify the original spelling before zipfile normalizes it.
            self.assertEqual(len(name_suffix), 1)
            central_field = (46 + len(name) - 1, name_suffix)
            local_field = (30 + len(name) - 1, name_suffix)
        with self.archive.open('r+b') as stream:
            for offset, field in ((central, central_field), (local, local_field)):
                if field is not None:
                    relative, value = field
                    stream.seek(offset + relative)
                    stream.write(value)

    def assert_rejected(self, message):
        with patch('render3d_archive.verify_delivery') as verify:
            with self.assertRaisesRegex(Render3DError, message):
                restore_render(self.archive, self.destination)
            verify.assert_not_called()
        self.assertFalse(self.destination.exists())
        for wrapper in self.root.glob('.render-restore-*'):
            self.assertEqual(list(wrapper.iterdir()), [])

    def test_both_inventory_and_payload_require_regular_stored_entries(self):
        for name in (self.inventory, self.member):
            for mode in (stat.S_IFLNK << 16, stat.S_IFDIR << 16, 0x400):
                with self.subTest(name=name, mode=mode):
                    self.make_archive(altered=name, mode=mode)
                    self.assert_rejected('member must be a regular file')
            with self.subTest(name=name, encoding='deflated'):
                self.make_archive(altered=name, compression=zipfile.ZIP_DEFLATED)
                self.assert_rejected('member must be stored')

    def test_both_inventory_and_payload_reject_normalized_names(self):
        for attribute in ('inventory', 'member'):
            with self.subTest(entry=attribute):
                name = getattr(self, attribute)
                setattr(self, attribute, name + 'x')
                self.make_archive()
                self.patch_headers(name + 'x', name_suffix=b'\x00')
                self.assert_rejected('member name was normalized')
                setattr(self, attribute, name)

    def test_local_names_are_checked_before_inventory_read(self):
        for name in (self.inventory, self.member):
            with self.subTest(member=name):
                self.make_archive()
                self.patch_headers(name, local_field=(30, b'X'))
                with patch.object(module, '_read_inventory', side_effect=AssertionError('late name check')):
                    self.assert_rejected('local name')

    def test_member_disk_numbers_must_match_single_disk_directory(self):
        for name in (self.inventory, self.member):
            with self.subTest(member=name):
                self.make_archive()
                self.destination = self.root / ('out-' + name.split('/')[-1])
                self.patch_headers(name, central_field=(34, struct.pack('<H', 1)))
                self.assert_rejected('single disk')

    def test_both_inventory_and_payload_require_supported_flags(self):
        for name in (self.inventory, self.member):
            for flag in (1, 8, 32, 64):
                with self.subTest(name=name, flag=flag):
                    self.make_archive()
                    value = struct.pack('<H', flag)
                    self.patch_headers(name, central_field=(8, value), local_field=(6, value))
                    self.assert_rejected('unsupported ZIP flags')
            self.make_archive()
            self.patch_headers(name, local_field=(6, struct.pack('<H', 1)))
            self.assert_rejected('local encoding differs')

    def test_both_inventory_and_payload_require_exact_stored_sizes(self):
        for name in (self.inventory, self.member):
            with self.subTest(name=name):
                self.make_archive()
                with zipfile.ZipFile(self.archive) as archive:
                    value = struct.pack('<I', archive.getinfo(name).file_size + 1)
                self.patch_headers(name, central_field=(20, value), local_field=(18, value))
                self.assert_rejected('stored and declared sizes differ')
                self.make_archive()
                self.patch_headers(name, local_field=(18, value))
                self.assert_rejected('local sizes differ')

    def test_member_hash_detects_same_size_change(self):
        self.payload = b'Payload bytes'
        self.make_archive()
        self.assert_rejected('Archived file hash differs')

    def test_duplicate_member_is_rejected(self):
        with self.assertWarnsRegex(UserWarning, 'Duplicate name'):
            self.make_archive(extra=[(self.member, self.payload)])
        self.assert_rejected('duplicate entries')

    def test_unindexed_local_record_is_rejected_anywhere_before_the_directory(self):
        self.make_archive()
        with zipfile.ZipFile(self.archive) as archive:
            indexed = [(name, archive.read(name)) for name in archive.namelist()]
        hidden = 'payload/unindexed'
        for position in range(len(indexed) + 1):
            with self.subTest(position=position):
                members = indexed.copy()
                members.insert(position, (hidden, b'unindexed fixture bytes'))
                with zipfile.ZipFile(self.archive, 'w') as archive:
                    for name, data in members:
                        archive.writestr(name, data)
                    directory = archive.start_dir

                # Keep the entire local record and omit only its central entry.
                data = self.archive.read_bytes()
                entry = directory + sum(zipfile.sizeCentralDir + len(name) for name, _ in indexed[:position])
                entry_end = entry + zipfile.sizeCentralDir + len(hidden)
                end = len(data) - zipfile.sizeEndCentDir
                end_record = bytearray(data[end:])
                struct.pack_into('<HHI', end_record, 8, len(indexed), len(indexed),
                                 end - directory - (entry_end - entry))
                self.archive.write_bytes(data[:entry] + data[entry_end:end] + end_record)
                self.destination = self.root / f'restored-{position}'
                self.assert_rejected('local records must exactly cover the payload area')

    def test_overlapping_indexed_local_records_are_rejected(self):
        other = 'payload/other'
        self.files.append(dict(self.files[0], path='other'))
        self.make_archive(extra=[(other, self.payload)])
        with zipfile.ZipFile(self.archive) as archive:
            offset = archive.getinfo(self.member).header_offset
        self.patch_headers(other, central_field=(42, struct.pack('<I', offset)))
        self.assert_rejected('local records must exactly cover the payload area')

    def test_listed_case_alias_is_rejected(self):
        self.files.append(dict(self.files[0], path='FRAME'))
        self.make_archive(extra=[('payload/FRAME', self.payload)])
        self.assert_rejected('Archive paths alias')

    def test_inventory_membership_is_checked_before_aliases(self):
        self.files.extend(dict(self.files[0], path=name) for name in ('FRAME', 'missing/leaf'))
        self.make_archive(extra=[('payload/FRAME', self.payload), ('payload/unlisted', self.payload)])
        self.assert_rejected('unlisted or missing entries')

    def test_files_and_implicit_directories_share_an_entry_budget(self):
        nested = 'one/two/three/frame'
        self.files.append(dict(self.files[0], path=nested))
        self.make_archive(extra=[('payload/' + nested, self.payload)])
        with patch.object(module, 'MAX_FILES', 4):
            self.assert_rejected('file and directory budget exceeded')

    def test_implicit_directories_cannot_alias_or_conflict_with_a_file(self):
        for first, second in (('é/one', 'e\u0301/two'), ('parent/one', 'PARENT/two'), ('frame', 'frame/child')):
            with self.subTest(first=first, second=second):
                template = self.files[0]
                self.files = [dict(template, path=name) for name in (first, second)]
                self.member = 'payload/' + first
                self.make_archive(extra=[('payload/' + second, self.payload)])
                self.assert_rejected('Archive paths alias or conflict')

    def test_restore_limits_component_bytes_in_files_and_directories(self):
        component = '界' * 84 + '.log'
        for name in ('logs/' + component, component + '/frame'):
            with self.subTest(name=name):
                self.files[0]['path'] = name
                self.member = 'payload/' + name
                self.make_archive()
                self.assert_rejected('component')

    def test_creation_bounds_encoded_inventory_before_verification(self):
        source = self.root / 'source'
        source.mkdir()
        (source / ('界' * 30)).write_bytes(b'file')
        with patch.object(module, 'MAX_INDEX', 240), patch.object(module, 'verify_delivery') as verify:
            with self.assertRaisesRegex(Render3DError, 'inventory too large'):
                archive_render(source, self.archive)
            verify.assert_not_called()
        self.assertFalse(self.archive.exists())

    def test_full_payload_with_long_names_fits_encoded_budget(self):
        source = self.root / 'delivery'
        source.mkdir()
        for number in range(16):
            (source / ('a' * 178 + f'{number:02}')).write_bytes(b'x')
        # Both the inventory and central directory fit independently.
        with patch.multiple(module, MAX_FILES=16, MAX_TOTAL=16, MAX_INDEX=5000), \
                patch.object(module, 'verify_delivery'):
            archive_render(source, self.archive)
            restore_render(self.archive, self.destination)
        self.assertEqual(sorted(p.name for p in self.destination.iterdir()),
                         sorted(p.name for p in source.iterdir()))

    def test_windows_device_members_are_rejected(self):
        cases = (('logs/COM¹.txt', 'Windows device path'), ('lPt²/log.txt', 'Windows device path'),
                 ('logs/LPT³', 'Windows device path'), ('logs/NUL .txt', 'nonportable'),
                 ('AuX  .data/evidence', 'nonportable'))
        for number, (name, message) in enumerate(cases):
            with self.subTest(name=name):
                self.destination = self.root / f'restored-{number}'
                self.files[0]['path'] = name
                self.member = 'payload/' + name
                self.make_archive()
                self.assert_rejected(message)


@unittest.skipUnless(fixtures.DEPENDENCIES,'optional render decoders unavailable')
class Archives(DeliveryFixture):
    def test_roundtrip_preserves_actual_pixels_and_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            report=restore_render(root/'film.zip',root/'restored')
            self.assertEqual(report['decoded_frames'],2)
            self.assertEqual((delivery/'frames/000000.png').read_bytes(),(root/'restored/frames/000000.png').read_bytes())
            self.assertEqual((snapshot/'snapshot.json').read_bytes(),(root/'restored/snapshot/snapshot.json').read_bytes())
            with self.assertRaises(Render3DError):restore_render(root/'film.zip',root/'restored')

    def test_archive_and_restore_recheck_png_chunk_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            request, delivery, snapshot = self.delivery(root)
            result = json.loads((delivery / 'result.json').read_bytes())
            report = json.loads((delivery / 'verification.json').read_bytes())
            reference = result['images'][0]['file']
            frame = delivery / reference['path']
            # Earlier verifiers accepted gAMA after IDAT. Keep every receipt
            # consistent so that only fresh PNG verification can reject it.
            data = frame.read_bytes()
            gamma = b'gAMA' + struct.pack('>I', 45455)
            chunk = struct.pack('>I', 4) + gamma + struct.pack('>I', zlib.crc32(gamma))
            frame.write_bytes(data[:-12] + chunk + data[-12:])
            reference.update(bytes=frame.stat().st_size, sha256=sha256(frame))
            report['images'][0].update(reference)
            report['output_bytes'] += len(chunk)
            for ref, document in ((result['manifest'], {'images': result['images']}),
                                  (result['verification']['evidence'], report)):
                path = delivery / ref['path']
                atomic_json(path, document)
                ref.update(bytes=path.stat().st_size, sha256=sha256(path))
            atomic_json(delivery / 'result.json', result)

            with self.subTest(operation='archive'):
                with self.assertRaisesRegex(Render3DError, 'must precede IDAT') as caught:
                    archive_render(delivery, root / 'film.zip', request=request, snapshot_root=snapshot)
                self.assertEqual(caught.exception.report['path'], reference['path'])
                self.assertFalse((root / 'film.zip').exists())
            with patch.object(module, 'verify_delivery'):
                archive_render(delivery, root / 'legacy.zip', request=request, snapshot_root=snapshot)
            with self.subTest(operation='restore'):
                with self.assertRaisesRegex(Render3DError, 'must precede IDAT') as caught:
                    restore_render(root / 'legacy.zip', root / 'restored')
                self.assertEqual(caught.exception.report['path'], reference['path'])
                self.assertFalse((root / 'restored').exists())

    def test_unlisted_traversal_and_tampering_fail_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            with zipfile.ZipFile(root/'film.zip') as original:records=[(i.filename,original.read(i)) for i in original.infolist()]
            for mode in ('traversal','corrupt','alias'):
                path=root/(mode+'.zip')
                with zipfile.ZipFile(path,'w') as archive:
                    for name,data in records:
                        if mode=='corrupt' and name.endswith('000000.png'):data=b'bad'
                        archive.writestr(name,data)
                    if mode=='traversal':archive.writestr('../escape',b'bad')
                    if mode=='alias':archive.writestr('payload/FRAMES/x',b'bad')
                with self.subTest(mode=mode),self.assertRaises(Render3DError):restore_render(path,root/mode)
                self.assertFalse((root/mode).exists())

    def test_racing_restore_destination_survives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            destination = root / 'race'
            verify = module.verify_delivery

            def race(stage, inventory):
                report = verify(stage, inventory)
                destination.mkdir()
                (destination/'user').write_text('retain')
                return report

            with patch.object(module, 'verify_delivery', side_effect=race):
                with self.assertRaises(Render3DError):restore_render(root/'film.zip',destination)
            self.assertEqual((destination/'user').read_text(),'retain')

    @unittest.skipUnless(hasattr(__import__('os'),'mkfifo'),'FIFO support required')
    def test_inventoried_file_replaced_with_fifo_rejects_without_blocking(self):
        import os
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            item=source/'file';item.write_bytes(b'original')
            source=source.resolve()
            item=source/'file'
            identity=module._identity(source.stat())
            inventory=module._inventory(source,identity)
            item.unlink();os.mkfifo(item)
            with self.assertRaises(Render3DError):
                module._copy_file(source,root/'target',inventory[0],identity)

    @unittest.skipUnless(hasattr(__import__('os'),'mkfifo'),'FIFO support required')
    def test_restore_archive_replaced_with_fifo_rejects_without_blocking(self):
        import os
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            path=root/'film.zip';archive_render(delivery,path,request=request,snapshot_root=snapshot)
            original=module._capture_archive
            def replace(name):
                path.unlink();os.mkfifo(path);return original(name)
            with patch('render3d_archive._capture_archive',side_effect=replace):
                with self.assertRaises(Render3DError):restore_render(path,root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_oversized_central_directory_rejects_before_zipfile_allocation(self):
        import struct
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'huge.zip'
            path.write_bytes(struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,1,1,1024**3,0,0))
            with patch('render3d_archive.zipfile.ZipFile',side_effect=AssertionError('must not allocate')):
                with self.assertRaises(Render3DError):restore_render(path,root/'restored')

    def test_forged_entry_count_rejected_before_zipfile_allocation(self):
        import struct
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'forged.zip'
            header=bytearray(46);header[:4]=b'PK\x01\x02';struct.pack_into('<H',header,28,1)
            central=(bytes(header)+b'x')*10
            path.write_bytes(central+struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,1,1,len(central),0,0))
            with patch('render3d_archive.zipfile.ZipFile',side_effect=AssertionError('must not allocate')):
                with self.assertRaises(Render3DError):restore_render(path,Path(temporary)/'result')
