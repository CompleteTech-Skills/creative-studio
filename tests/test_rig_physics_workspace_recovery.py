"""Conservative, same-parent recovery for prepared physics workspaces."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_workspace_recovery as recovery
import physics_backends as physics
from physics_backend_example import build_inputs
from unittest.mock import patch


@unittest.skipUnless(os.name == 'posix', 'Advisory workspace recovery currently requires POSIX.')
class PreparedWorkspaceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='physics-recovery-')
        self.addCleanup(self.temporary.cleanup)
        self.parent = Path(self.temporary.name)
        self.prefix = 'hatch-physics-prepared-'

    def test_live_idle_reservation_is_preserved_until_close(self):
        live = recovery.reserve(self.parent, prefix=self.prefix)
        self.addCleanup(live.close)
        live_path = live.path
        self.assertTrue(live_path.is_dir())

        other = recovery.reserve(self.parent, prefix=self.prefix)
        try:
            self.assertTrue(live_path.is_dir())
            self.assertNotEqual(live_path, other.path)
        finally:
            other.close()

        live.close()
        self.assertFalse(live_path.exists())

    def test_symlinked_parent_resolves_for_reservation_and_backend(self):
        target = self.parent / 'target'
        target.mkdir()
        link = self.parent / 'linked-temp'
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('Directory symlinks are unavailable.')

        workspace = recovery.reserve(link, prefix=self.prefix)
        try:
            self.assertEqual(workspace.path.parent, target.resolve())
            self.assertTrue(workspace.path.is_dir())
        finally:
            workspace.close()
        self.assertFalse(workspace.path.exists())

        world, payloads = build_inputs()
        backend = physics.BlenderBackend('/not/installed/blender')
        identity = dict(id='blender', adapter_version='1.0.0', solver_name='test',
                        solver_version='test', application_version='test', platform=sys.platform,
                        precision='mixed', device='cpu', executable_sha256='0' * 64)
        with patch.object(tempfile, 'tempdir', str(link)), \
                patch.object(backend, '_discover', return_value=identity):
            prepared = backend.prepare(world, payloads)
            try:
                self.assertEqual(prepared.root.parent, target.resolve())
                self.assertTrue(prepared.root.is_dir())
            finally:
                backend.cleanup(prepared)
            self.assertFalse(prepared.root.exists())

    @unittest.skipUnless(os.name == 'posix', 'SIGKILL is a POSIX process signal.')
    def test_sigkill_reclaims_only_after_process_lease_dies(self):
        source_root = Path(__file__).resolve().parents[1]
        child_code = (
            'import sys,time; '
            f"sys.path.insert(0, {str(source_root / 'scripts')!r}); "
            'import physics_workspace_recovery as r; '
            f"w=r.reserve({str(self.parent)!r}, prefix={self.prefix!r}); "
            'print(w.path, flush=True); time.sleep(60)'
        )
        child = subprocess.Popen([sys.executable, '-c', child_code], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        def close_child():
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            child.stdout.close()
            child.stderr.close()
        self.addCleanup(close_child)
        abandoned_text = child.stdout.readline().strip()
        self.assertTrue(abandoned_text)
        abandoned = Path(abandoned_text)
        self.assertTrue(abandoned.is_dir())
        child.send_signal(signal.SIGKILL)
        child.wait(timeout=5)

        next_workspace = recovery.reserve(self.parent, prefix=self.prefix)
        try:
            self.assertFalse(abandoned.exists())
            self.assertTrue(next_workspace.path.is_dir())
        finally:
            next_workspace.close()

    def test_unavailable_collector_skips_reclaim(self):
        with patch.object(recovery, '_collector', side_effect=PermissionError('unavailable')), \
             patch.object(recovery, '_reclaim') as reclaim:
            workspace = recovery.reserve(self.parent, prefix=self.prefix)
            self.assertTrue(workspace.path.is_dir())
            workspace.close()
            reclaim.assert_not_called()

    def test_busy_collector_skips_reclaim_without_blocking(self):
        import fcntl

        source_root = Path(__file__).resolve().parents[1]
        child_code = (
            'import sys; '
            f"sys.path.insert(0, {str(source_root / 'scripts')!r}); "
            'import physics_workspace_recovery as r; '
            f"w=r.reserve({str(self.parent)!r}, prefix={self.prefix!r}); "
            'print(w.path, flush=True)'
        )
        # The child exits without closing its lease, leaving a recoverable directory.
        abandoned = Path(subprocess.check_output(
            [sys.executable, '-c', child_code], text=True, timeout=10).strip())
        self.assertTrue(abandoned.is_dir())
        parent_fd = os.open(self.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.skipTest('Directory advisory locks are unavailable.')
            # A separate process ensures a blocking collector lock cannot hang the suite.
            result = subprocess.run([sys.executable, '-c', child_code + '; w.close()'],
                                    capture_output=True, text=True, timeout=5, check=True)
            self.assertTrue(result.stdout.strip())
            self.assertTrue(abandoned.is_dir())
        finally:
            os.close(parent_fd)

        workspace = recovery.reserve(self.parent, prefix=self.prefix)
        try:
            self.assertFalse(abandoned.exists())
        finally:
            workspace.close()

    def test_closed_workspace_leaves_parent_empty(self):
        workspace = recovery.reserve(self.parent, prefix=self.prefix)
        workspace.close()
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_failed_reservation_preserves_an_existing_marker(self):
        marker = self.parent / (self.prefix + 'collision.hatch-lock')
        marker.write_text('keep')
        with patch.object(recovery.secrets, 'token_hex', return_value='collision'):
            with self.assertRaises(FileExistsError):
                recovery.reserve(self.parent, prefix=self.prefix)
        self.assertEqual(list(self.parent.iterdir()), [marker])
        self.assertEqual(marker.read_text(), 'keep')

    def test_failed_reservation_preserves_a_replaced_marker(self):
        def replace_before_failure(fd):
            marker, = self.parent.glob('*.hatch-lock')
            marker.unlink()
            marker.write_text('keep')
            raise OSError('sync failed')

        with patch.object(os, 'fsync', replace_before_failure):
            with self.assertRaisesRegex(OSError, 'sync failed'):
                recovery.reserve(self.parent, prefix=self.prefix)
        replacement, = self.parent.iterdir()
        self.assertEqual(replacement.read_text(), 'keep')

    def test_failed_reservation_preserves_a_replaced_directory(self):
        def replace_before_failure(fd):
            workspace, = (path for path in self.parent.iterdir() if path.is_dir())
            workspace.rename(self.parent / 'displaced')
            workspace.mkdir()
            raise OSError('sync failed')

        with patch.object(os, 'fsync', replace_before_failure):
            with self.assertRaisesRegex(OSError, 'sync failed'):
                recovery.reserve(self.parent, prefix=self.prefix)
        replacement, = self.parent.glob(self.prefix + '*')
        self.assertTrue(replacement.is_dir())

    def test_missing_marker_and_symlink_entries_are_untouched(self):
        missing = self.parent / (self.prefix + 'missing-marker')
        missing.mkdir()
        payload = missing / 'payload'
        payload.write_text('keep')
        target = self.parent / 'unrelated'
        target.mkdir()
        (target / 'payload').write_text('keep')
        link = self.parent / (self.prefix + 'link')
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('Directory symlinks are unavailable.')

        workspace = recovery.reserve(self.parent, prefix=self.prefix)
        workspace.close()
        self.assertEqual(payload.read_text(), 'keep')
        self.assertTrue(link.is_symlink())
        self.assertEqual((target / 'payload').read_text(), 'keep')

    def test_path_substitution_is_not_removed_by_close(self):
        workspace = recovery.reserve(self.parent, prefix=self.prefix)
        original = workspace.path
        displaced = self.parent / 'displaced-workspace'
        original.rename(displaced)
        original.mkdir()
        marker = original / 'operator-data'
        marker.write_text('preserve')

        workspace.close()
        self.assertEqual(marker.read_text(), 'preserve')
        self.assertTrue(displaced.is_dir())


    @unittest.skipUnless(os.name == 'posix', 'SIGKILL is a POSIX process signal.')
    def test_competing_collectors_reclaim_abandoned_workspace_once(self):
        source_root = Path(__file__).resolve().parents[1]
        child_code = (
            'import sys,time; '
            f"sys.path.insert(0, {str(source_root / 'scripts')!r}); "
            'import physics_workspace_recovery as r; '
            f"w=r.reserve({str(self.parent)!r}, prefix={self.prefix!r}); "
            'print(w.path, flush=True); time.sleep(60)'
        )
        child = subprocess.Popen([sys.executable, '-c', child_code], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        def close_child():
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            child.stdout.close()
            child.stderr.close()
        self.addCleanup(close_child)
        abandoned = Path(child.stdout.readline().strip())
        self.assertTrue(abandoned.is_dir())
        child.send_signal(signal.SIGKILL)
        child.wait(timeout=5)

        barrier = threading.Barrier(2)
        paths = []
        errors = []
        result_lock = threading.Lock()

        def collect_and_reserve():
            try:
                barrier.wait(timeout=5)
                workspace = recovery.reserve(self.parent, prefix=self.prefix)
                with result_lock:
                    paths.append(workspace.path)
                workspace.close()
            except BaseException as error:
                with result_lock:
                    errors.append(error)

        threads = [threading.Thread(target=collect_and_reserve) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertFalse(abandoned.exists())
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_backend_holds_idle_workspace_lease_until_cleanup(self):
        world, payloads = build_inputs()
        backend = physics.BlenderBackend('/not/installed/blender')
        identity = dict(id='blender', adapter_version='1.0.0', solver_name='test',
                        solver_version='test', application_version='test', platform=sys.platform,
                        precision='mixed', device='cpu', executable_sha256='0' * 64)
        with patch.object(tempfile, 'tempdir', str(self.parent)), \
                patch.object(backend, '_discover', return_value=identity):
            prepared = backend.prepare(world, payloads)
            try:
                self.assertTrue(prepared.root.is_dir())
                owner = backend._owned[prepared.token]
                self.assertEqual(owner['workspace'].path, prepared.root)
                probe = recovery.reserve(self.parent, prefix=self.prefix)
                try:
                    self.assertTrue(prepared.root.is_dir())
                    self.assertNotEqual(probe.path, prepared.root)
                finally:
                    probe.close()
            finally:
                backend.cleanup(prepared)
            self.assertFalse(prepared.root.exists())

    def test_collector_cannot_lock_marker_before_its_owner(self):
        marker = recovery._marker
        reclaim = recovery._reclaim

        def reserve_during_scan(pfd, prefix, fcntl):
            # The first reservation holds the parent lock. Resume its scan
            # just after the second creates its marker, before it can flock.
            def interleave(parent_fd, name, create=False):
                fd = marker(parent_fd, name, create)
                if create:
                    reclaim(pfd, prefix, fcntl)
                else:
                    # Keep any probe lock alive until the owner tries to lock.
                    self.addCleanup(os.close, os.dup(fd))
                return fd

            with patch.object(recovery, '_marker', interleave):
                with recovery.reserve(self.parent, prefix=prefix) as owner:
                    self.assertTrue(owner.path.is_dir())

        with patch.object(recovery, '_reclaim', side_effect=reserve_during_scan) as scan:
            with recovery.reserve(self.parent, prefix=self.prefix) as collector:
                self.assertTrue(collector.path.is_dir())
            scan.assert_called_once()
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_concurrent_reservations_and_collectors_complete(self):
        barrier = threading.Barrier(4)
        paths = []
        errors = []
        lock = threading.Lock()

        def reserve_one():
            try:
                barrier.wait(timeout=5)
                workspace = recovery.reserve(self.parent, prefix=self.prefix)
                with lock:
                    paths.append(workspace.path)
                workspace.close()
            except BaseException as error:
                with lock:
                    errors.append(error)

        threads = [threading.Thread(target=reserve_one) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(paths), 4)
        self.assertEqual(len(set(paths)), 4)


if __name__ == '__main__':
    unittest.main()
