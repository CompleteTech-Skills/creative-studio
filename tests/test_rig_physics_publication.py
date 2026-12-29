"""Descriptor publication tests using a retained solver cache."""
from contextlib import chdir
import errno
import builtins
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import atomic_publish
import physics_backends as physics
import physics_publication as publication

CACHE = Path(__file__).resolve().parent / 'results/physics-backends-20261024/pybullet-demo/cache'


@unittest.skipUnless(atomic_publish.private_stage_fd_supported(), 'descriptor staging unavailable')
class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dest = self.root / 'out'

    def export(self):
        return physics.export_animation(CACHE, self.dest)

    def test_deadline_with_pinned_parent_and_demo_workspace(self):
        def build(scratch):
            publication.write_inventory(scratch, {'nested': b'demo'})
            return {'result': b'checked'}

        def expired():
            self.assertFalse(self.dest.exists())
            self.assertEqual(list(next(self.root.glob('.physics-demo-*')).iterdir()), [])
            stage = next(self.root.glob('.physics-export-*'))
            self.assertEqual((stage / 'payload/result').read_bytes(), b'checked')
            raise TimeoutError('deadline')

        with atomic_publish.pinned_directory_fd(self.root) as parent:
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                publication.publish_checked_directory(
                    Path('out'), build, parent_fd=parent, workspace=True, before_commit=expired)
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(next(self.root.glob('.physics-export-*')).iterdir()), [])

    def test_retained_cache_export(self):
        report = self.export()
        data = (self.dest / 'transforms.json').read_bytes()
        manifest = json.loads((self.dest / 'export.json').read_bytes())
        self.assertEqual(report['status'], 'exported')
        self.assertEqual(report['destination'], str(self.dest))
        self.assertEqual(report['requested_destination'], str(self.dest))
        self.assertIsNone(report['cleanup_diagnostic'])
        self.assertEqual(list(next(self.root.glob('.physics-export-*')).iterdir()), [])
        self.assertEqual(hashlib.sha256(data).hexdigest(), manifest['sha256'])
        self.assertEqual(len(data), manifest['bytes'])
        self.assertEqual(report['sha256'], manifest['sha256'])

    @unittest.skipUnless(sys.platform.startswith('linux') and os.geteuid() != 0,
                         'requires unprivileged Linux permissions')
    def test_search_only_ancestor(self):
        run = self.root / 'run'
        run.mkdir(mode=0o700)
        self.addCleanup(self.root.chmod, 0o700)
        self.root.chmod(0o100)
        self.check_destinations(run)

    @unittest.skipUnless(sys.platform.startswith('linux') and os.geteuid() != 0,
                         'requires unprivileged Linux permissions')
    def test_write_search_only_parent(self):
        self.addCleanup(self.root.chmod, 0o700)
        self.root.chmod(0o300)
        self.check_destinations(self.root)

    def check_destinations(self, parent):
        occupied = parent / 'occupied'
        occupied.mkdir()
        (occupied / 'existing').write_bytes(b'keep')

        with self.subTest(destination='fresh'):
            self.dest = parent / 'out'
            report = self.export()
            self.assertEqual(report['destination'], str(self.dest))
            self.assertTrue((self.dest / 'transforms.json').is_file())

        with self.subTest(destination='occupied'):
            self.dest = occupied
            with self.assertRaises(physics.BackendError) as error:
                self.export()
            self.assertEqual(error.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
            self.assertEqual((occupied / 'existing').read_bytes(), b'keep')

    def test_outer_stage_replaced(self):
        rename = publication.rename_no_replace_at
        def swap(source_fd, source, dest_fd, dest):
            stage = next(self.root.glob('.physics-export-*'))
            stage.rename(self.root / 'held')
            stage.mkdir()
            (stage / 'foreign').write_text('foreign')
            rename(source_fd, source, dest_fd, dest)
        with patch.object(publication, 'rename_no_replace_at', side_effect=swap):
            self.export()
        self.assertTrue((self.dest / 'transforms.json').is_file())
        self.assertEqual((next(self.root.glob('.physics-export-*')) / 'foreign').read_text(), 'foreign')

    def test_inner_payload_replaced(self):
        verify = publication._verify_payload
        def swap(fd, expected):
            stage = next(self.root.glob('.physics-export-*'))
            (stage / 'payload').rename(stage / 'original')
            (stage / 'payload').mkdir()
            return verify(fd, expected)
        with patch.object(publication, '_verify_payload', side_effect=swap):
            with self.assertRaises(physics.BackendError) as error:
                self.export()
        self.assertEqual(error.exception.report['code'], 'PHYSICS_PUBLICATION_UNAVAILABLE')
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(next(self.root.glob('.physics-export-*')).iterdir()), [])

    def test_cleanup_failure_after_commit(self):
        with patch.object(atomic_publish, '_clear_private_directory_fd',
                          side_effect=OSError(errno.EIO, 'cleanup failed')):
            report = self.export()
        self.assertEqual(report['status'], 'exported')
        self.assertEqual(report['destination'], str(self.dest))
        self.assertEqual(report['requested_destination'], str(self.dest))
        self.assertIn('cleanup failed', report['cleanup_diagnostic'])
        self.assertTrue((self.dest / 'transforms.json').is_file())
        self.assertTrue((self.dest / 'export.json').is_file())

    def test_cleanup_interrupt_after_commit_propagates(self):
        for exception in (KeyboardInterrupt, SystemExit):
            with self.subTest(exception=exception):
                self.dest = self.root / exception.__name__
                with patch.object(atomic_publish, '_clear_private_directory_fd',
                                  side_effect=exception):
                    with self.assertRaises(exception):
                        self.export()
                self.assertTrue((self.dest / 'transforms.json').is_file())

    def test_missing_publication_dependency_reports_backend_error(self):
        original_import = builtins.__import__
        def missing_primitive(name, *args, **kwargs):
            if name == 'physics_publication':
                raise ImportError('missing pinned_directory_fd')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=missing_primitive):
            with self.assertRaises(physics.BackendError) as error:
                self.export()
        self.assertEqual(error.exception.report['code'], 'PHYSICS_DEPENDENCY')
        self.assertFalse(self.dest.exists())

    def test_changed_inventory_is_rejected(self):
        verify = publication._verify_payload
        for change in ('changed', 'extra', 'removed', 'link'):
            with self.subTest(change=change):
                def mutate(fd, expected):
                    if change == 'changed':
                        with os.fdopen(os.open('transforms.json', os.O_WRONLY | os.O_TRUNC, dir_fd=fd), 'wb') as f:
                            f.write(b'changed')
                    elif change == 'extra':
                        os.close(os.open('extra', os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd))
                    else:
                        os.unlink('transforms.json', dir_fd=fd)
                        if change == 'link':
                            os.symlink('export.json', 'transforms.json', dir_fd=fd)
                    return verify(fd, expected)
                with patch.object(publication, '_verify_payload', side_effect=mutate):
                    with self.assertRaises(physics.BackendError):
                        self.export()
                self.assertFalse(self.dest.exists())

    def test_dangling_link_at_admission_prevents_staging(self):
        def pin(path, **kwargs):
            self.dest.symlink_to('missing')
            return atomic_publish.pinned_directory_fd(path, **kwargs)

        with patch.object(publication, 'pinned_directory_fd', side_effect=pin):
            with self.assertRaises(physics.BackendError) as error:
                self.export()
        self.assertEqual(error.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual(list(self.root.iterdir()), [self.dest])
        self.assertEqual(os.readlink(self.dest), 'missing')

    def test_serialization_error_keeps_schema_code(self):
        canonical = physics.canonical

        def reject(value):
            if isinstance(value, dict) and value.get('kind') == 'hatch-physics-transform-animation':
                raise physics.BackendError('PHYSICS_SCHEMA', 'Invalid animation')
            return canonical(value)

        with patch.object(physics, 'canonical', side_effect=reject):
            with self.assertRaises(physics.BackendError) as error:
                self.export()
        self.assertEqual(error.exception.report['code'], 'PHYSICS_SCHEMA')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_racing_destination_survives(self):
        rename = publication.rename_no_replace_at
        def compete(source_fd, source, dest_fd, dest):
            self.dest.mkdir()
            (self.dest / 'foreign').write_text('kept')
            rename(source_fd, source, dest_fd, dest)
        with patch.object(publication, 'rename_no_replace_at', side_effect=compete):
            with self.assertRaises(physics.BackendError) as error:
                self.export()
        self.assertEqual(error.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual((self.dest / 'foreign').read_text(), 'kept')

    def test_failed_write_does_not_publish(self):
        with patch.object(publication, '_write_file', side_effect=OSError(errno.ENOSPC, 'full')):
            with self.assertRaises(physics.BackendError):
                self.export()
        self.assertFalse(self.dest.exists())

    def test_concurrent_writers_publish_once(self):
        barrier = threading.Barrier(2)
        rename = publication.rename_no_replace_at
        outcomes = []
        def compete(*args):
            barrier.wait(timeout=10)
            return rename(*args)
        def run():
            try:
                outcomes.append(self.export()['status'])
            except physics.BackendError as exc:
                outcomes.append(exc.report['code'])
        with patch.object(publication, 'rename_no_replace_at', side_effect=compete):
            threads = [threading.Thread(target=run) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
        self.assertCountEqual(outcomes, ['exported', 'PHYSICS_DESTINATION_EXISTS'])
        data = (self.dest / 'transforms.json').read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), json.loads((self.dest / 'export.json').read_bytes())['sha256'])

    def test_stable_parent_symlink_preserves_requested_path(self):
        (self.root / 'run1').mkdir()
        (self.root / 'current').symlink_to('run1', target_is_directory=True)
        with chdir(self.root):
            requested = Path('current/out').absolute()
            report = physics.export_animation(CACHE, 'current/out')
        self.assertEqual(report['requested_destination'], str(requested))
        self.assertEqual(report['destination'], str(requested))
        self.assertTrue((requested / 'transforms.json').is_file())

    def test_parent_symlink_switched_during_publication(self):
        original = self.root / 'run1'
        original.mkdir()
        replacement = self.root / 'run2' / 'out'
        replacement.mkdir(parents=True)
        current = self.root / 'current'
        current.symlink_to(original, target_is_directory=True)
        self.dest = current / 'out'
        rename = publication.rename_no_replace_at

        def switch(*args):
            current.unlink()
            current.symlink_to(replacement.parent, target_is_directory=True)
            return rename(*args)

        with patch.object(publication, 'rename_no_replace_at', side_effect=switch):
            report = self.export()
        self.assertEqual(report['status'], 'exported')
        self.assertIsNone(report['destination'])
        self.assertEqual(report['requested_destination'], str(self.dest))
        self.assertTrue((original / 'out' / 'transforms.json').is_file())
        self.assertEqual(list(replacement.iterdir()), [])

    def test_parent_replaced_during_serialization(self):
        parent = self.root / 'run'
        parent.mkdir()
        self.dest = parent / 'out'
        archived = self.root / 'archived'
        canonical = physics.canonical

        def rotate(value):
            if isinstance(value, dict) and value.get('kind') == 'hatch-physics-transform-animation':
                parent.rename(archived)
                parent.mkdir()
            return canonical(value)

        with patch.object(physics, 'canonical', side_effect=rotate):
            report = self.export()
        self.assertEqual(list(parent.iterdir()), [])
        self.assertTrue((archived / 'out' / 'transforms.json').is_file())
        self.assertTrue((archived / 'out' / 'export.json').is_file())
        self.assertEqual(report['status'], 'exported')
        self.assertIsNone(report['destination'])
        self.assertEqual(report['requested_destination'], str(self.dest))

    def test_parent_moved_during_publication(self):
        parent = self.root / 'parent'
        parent.mkdir()
        self.dest = parent / 'out'
        moved = self.root / 'moved'
        rename = publication.rename_no_replace_at
        def move(*args):
            parent.rename(moved)
            parent.mkdir()
            (parent / 'foreign').write_text('kept')
            (parent / 'out').mkdir()
            (parent / 'out' / 'foreign').write_text('unrelated')
            rename(*args)
        with patch.object(publication, 'rename_no_replace_at', side_effect=move):
            report = self.export()
        self.assertEqual(report['status'], 'exported')
        self.assertIsNone(report['destination'])
        self.assertEqual(report['requested_destination'], str(self.dest))
        self.assertEqual((self.dest / 'foreign').read_text(), 'unrelated')
        self.assertEqual((parent / 'foreign').read_text(), 'kept')
        self.assertTrue((moved / 'out' / 'transforms.json').is_file())


class UnsupportedStagingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / 'out'

    def assert_export_error(self, code):
        with self.assertRaises(physics.BackendError) as error:
            physics.export_animation(CACHE, self.dest)
        self.assertEqual(error.exception.report['code'], code)

    def assert_staging_rejected(self, expected_errno, export_code):
        def build_files():
            self.fail('Unsupported staging must reject the destination before serialization')

        with patch.object(atomic_publish, 'private_stage_fd_supported', return_value=False):
            with self.assertRaises(OSError) as error:
                publication.publish_checked_directory(self.dest, build_files)
            self.assertEqual(error.exception.errno, expected_errno)

            # Only hosts that can read the retained cache reach publication.
            if os.open in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW'):
                self.assert_export_error(export_code)

    def test_unsupported_cache_reads_precede_destination_checks(self):
        if os.open in os.supports_dir_fd:
            self.enterContext(patch.object(os, 'supports_dir_fd', os.supports_dir_fd - {os.open}))
        with patch.object(publication, 'publish_checked_directory') as publish:
            self.assert_export_error('PHYSICS_PLATFORM_UNSUPPORTED')
            self.assertEqual(list(self.root.iterdir()), [])
            self.dest.mkdir()
            self.assert_export_error('PHYSICS_PLATFORM_UNSUPPORTED')
            publish.assert_not_called()

    def test_unsupported_descriptor_staging_creates_nothing(self):
        self.assert_staging_rejected(errno.ENOTSUP, 'PHYSICS_PUBLICATION_UNAVAILABLE')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_directory_is_preserved(self):
        self.dest.mkdir()
        marker = self.dest / 'existing'
        marker.write_bytes(b'keep')
        self.assert_staging_rejected(errno.EEXIST, 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual(marker.read_bytes(), b'keep')
        self.assertEqual(list(self.root.iterdir()), [self.dest])

    def test_dangling_link_is_preserved(self):
        try:
            self.dest.symlink_to('missing')
        except OSError as exc:
            if getattr(exc, 'winerror', None) == 1314:
                self.skipTest('Windows symlink privilege unavailable')
            raise
        self.assert_staging_rejected(errno.EEXIST, 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual(os.readlink(self.dest), 'missing')
        self.assertEqual(list(self.root.iterdir()), [self.dest])
