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

    def abandon(self):
        code = (
            'import sys; sys.path.insert(0, sys.argv[1]); '
            'import physics_workspace_recovery as r; '
            'w = r.reserve(sys.argv[2]); print(w.path)'
        )
        path = Path(subprocess.check_output(
            [sys.executable, '-c', code, str(Path(recovery.__file__).parent), str(self.parent)],
            text=True, timeout=10).strip())
        (path / 'payload').write_text('keep')
        return path, path.with_name(path.name + '.hatch-lock')

    def test_ambiguous_marker_preserves_workspace_and_marker(self):
        for case in ('duplicate', 'oversized', 'short read'):
            with self.subTest(case=case):
                path, marker = self.abandon()
                data = marker.read_bytes()
                if case == 'duplicate':
                    data = b'{"workspace_ino": -1, ' + data[1:]
                elif case == 'oversized':
                    data = data.ljust(512) + data
                else:
                    data += b'{}'
                marker.write_bytes(data)
                read = os.read

                def short_read(fd, size):
                    return read(fd, min(size, len(data) - 2) if case == 'short read' else size)

                with patch.object(os, 'read', short_read), recovery.reserve(self.parent):
                    self.assertTrue(path.is_dir())
                    self.assertEqual((path / 'payload').read_text(), 'keep')
                    self.assertEqual(marker.read_bytes(), data)

    def test_marker_must_still_be_private_and_named_after_lock(self):
        import fcntl

        for change in ('replace', 'unlink', 'link', 'chmod'):
            with self.subTest(change=change):
                path, marker = self.abandon()
                open_marker = recovery._marker

                def change_after_open(pfd, name, create=False):
                    fd = open_marker(pfd, name, create)
                    if name == marker.name and not create:
                        if change == 'replace':
                            marker.rename(self.parent / 'detached')
                            with marker.open('xb') as replacement:
                                os.fchmod(replacement.fileno(), 0o600)
                                fcntl.flock(replacement, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                self.addCleanup(os.close, os.dup(replacement.fileno()))
                                replacement.write(b'locked')
                        elif change == 'unlink':
                            marker.unlink()
                        elif change == 'link':
                            os.link(marker, self.parent / 'alias')
                        else:
                            marker.chmod(0o644)
                    return fd

                with patch.object(recovery, '_marker', change_after_open), recovery.reserve(self.parent):
                    self.assertTrue(path.is_dir())
                    self.assertEqual((path / 'payload').read_text(), 'keep')
                    if change == 'replace':
                        self.assertEqual(marker.read_bytes(), b'locked')
                    elif change != 'unlink':
                        self.assertTrue(marker.exists())

    def test_short_marker_write_rolls_back_reservation(self):
        write = os.write
        with patch.object(os, 'write', lambda fd, data: write(fd, data[:-1])):
            with self.assertRaises(OSError):
                recovery.reserve(self.parent)
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_reservation_rechecks_marker_before_handoff(self):
        sync = os.fsync

        def replace_marker(fd):
            sync(fd)
            if not os.path.samestat(os.fstat(fd), self.parent.stat()):
                marker, = self.parent.glob('*.hatch-lock')
                marker.unlink()
                marker.write_text('preserve')

        with patch.object(os, 'fsync', replace_marker), self.assertRaises(OSError):
            recovery.reserve(self.parent)
        replacement, = self.parent.iterdir()
        self.assertEqual(replacement.read_text(), 'preserve')

    def test_reservation_rechecks_directory_before_handoff(self):
        sync = os.fsync

        def replace_directory(fd):
            sync(fd)
            if os.path.samestat(os.fstat(fd), self.parent.stat()):
                path, = (p for p in self.parent.iterdir() if p.is_dir())
                path.rename(self.parent / 'displaced')
                path.mkdir()
                (path / 'payload').write_text('preserve')

        with patch.object(os, 'fsync', replace_directory), self.assertRaises(OSError):
            recovery.reserve(self.parent)
        replacement, = self.parent.glob(self.prefix + '*')
        self.assertEqual((replacement / 'payload').read_text(), 'preserve')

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

    def prepare_backend(self):
        world, payloads = build_inputs()
        backend = physics.BlenderBackend('/not/installed/blender')
        identity = dict(id='blender', adapter_version='1.0.0', solver_name='test',
                        solver_version='test', application_version='test', platform=sys.platform,
                        precision='mixed', device='cpu', executable_sha256='0' * 64)
        with patch.object(tempfile, 'tempdir', str(self.parent)), \
                patch.object(backend, '_discover', return_value=identity):
            return backend, backend.prepare(world, payloads)

    def test_backend_holds_idle_workspace_lease_until_cleanup(self):
        backend, prepared = self.prepare_backend()
        try:
            self.assertTrue(prepared.root.is_dir())
            owner = backend._owned[prepared.token]
            self.assertEqual(owner['workspace'].path, prepared.root)
            with recovery.reserve(self.parent, prefix=self.prefix) as probe:
                self.assertTrue(prepared.root.is_dir())
                self.assertNotEqual(probe.path, prepared.root)
        finally:
            backend.cleanup(prepared)
        self.assertFalse(prepared.root.exists())

    def test_cleanup_failure_retains_backend_lease_for_retry(self):
        backend, prepared = self.prepare_backend()
        source = next(p for p in (prepared.root / 'inputs').rglob('*') if p.is_file())
        unlink = os.unlink

        def deny_input(name, **kwargs):
            if name == source.name:
                raise PermissionError('input in use')
            unlink(name, **kwargs)

        try:
            with patch.object(os, 'unlink', deny_input):
                with self.assertRaisesRegex(PermissionError, 'input in use'):
                    backend.cleanup(prepared)
            with recovery.reserve(self.parent):
                self.assertTrue(source.is_file())
        finally:
            if prepared.token in backend._owned:
                backend.cleanup(prepared)
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_failed_collection_does_not_prevent_allocation_or_retry(self):
        path, marker = self.abandon()
        with patch.object(os, 'unlink', side_effect=PermissionError('busy')):
            probe = recovery.reserve(self.parent)
        probe.close()
        self.assertTrue((path / 'payload').exists())
        self.assertTrue(marker.exists())
        with recovery.reserve(self.parent):
            self.assertFalse(path.exists())
            self.assertFalse(marker.exists())

    def test_overlapping_close_calls_release_descriptors_once(self):
        from concurrent.futures import ThreadPoolExecutor

        workspace = recovery.reserve(self.parent)
        self.addCleanup(workspace.close)
        remove = recovery._remove_tree
        entered = threading.Event()
        overlap = threading.Event()

        def pause_removal(*args):
            if entered.is_set():
                overlap.set()
            entered.set()
            overlap.wait(timeout=0.5)
            return remove(*args)

        with patch.object(recovery, '_remove_tree', pause_removal), ThreadPoolExecutor(2) as pool:
            first = pool.submit(workspace.close)
            self.assertTrue(entered.wait(timeout=5))
            second = pool.submit(workspace.close)
            first.result(timeout=5)
            second.result(timeout=5)
        self.assertFalse(overlap.is_set())
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_failed_preparation_releases_lock_if_rollback_fails(self):
        with patch.object(physics, '_source_admission', side_effect=ValueError('bad input')), \
                patch.object(os, 'unlink', side_effect=PermissionError('busy')):
            with self.assertRaises(PermissionError):
                self.prepare_backend()
        abandoned, = (path for path in self.parent.iterdir() if path.is_dir())
        with recovery.reserve(self.parent):
            self.assertFalse(abandoned.exists())
        self.assertEqual(list(self.parent.iterdir()), [])

    def test_forked_child_cannot_use_or_close_parent_lease(self):
        backend, prepared = self.prepare_backend()
        self.addCleanup(backend.cleanup, prepared)
        workspace = backend._owned[prepared.token]['workspace']
        pid = os.fork()
        if not pid:
            try:
                with self.assertRaises(physics.BackendError) as error:
                    backend._owner(prepared)
                self.assertEqual(error.exception.report['code'], 'PHYSICS_OWNERSHIP')
                for fd in (workspace._fd, workspace._pfd):
                    with self.assertRaises(OSError):
                        os.fstat(fd)
                # The same descriptor numbers may now belong to another lease.
                with recovery.reserve(self.parent) as other:
                    workspace.close()
                    self.assertTrue(other.path.is_dir())
                    self.assertTrue(prepared.root.is_dir())
            except BaseException:
                os._exit(1)
            os._exit(0)
        self.assertEqual(os.waitpid(pid, 0)[1], 0)
        self.assertTrue(prepared.root.is_dir())

    def test_forked_helper_does_not_keep_killed_owner_lease(self):
        code = """
import os, select, signal, sys
sys.path.insert(0, sys.argv[1])
import physics_workspace_recovery as recovery
workspace = recovery.reserve(sys.argv[2])
if os.fork():
    signal.alarm(15)
    signal.pause()
print(workspace.path, flush=True)
if select.select([sys.stdin], [], [], 15)[0]:
    print(sys.stdin.readline().strip(), flush=True)
os._exit(0)
"""
        with subprocess.Popen([sys.executable, '-c', code, str(Path(recovery.__file__).parent),
                               str(self.parent)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as owner:
            try:
                path = Path(owner.stdout.readline().strip())
                self.assertTrue(path.is_dir())
            finally:
                owner.kill()
                owner.wait(timeout=5)
            with recovery.reserve(self.parent):
                owner.stdin.write('alive\n')
                owner.stdin.flush()
                self.assertEqual(owner.stdout.readline().strip(), 'alive')
                self.assertFalse(path.exists())

    def test_fork_during_collection_releases_both_locks_in_child(self):
        import select

        path, marker = self.abandon()
        reader, writer = os.pipe()
        ready, notify = os.pipe()
        pid = None

        def fork_and_skip(*args):
            nonlocal pid
            pid = os.fork()
            if not pid:
                os.close(writer)
                os.write(notify, b'1')
                select.select([reader], [], [], 15)
                os._exit(0)
            self.assertTrue(select.select([ready], [], [], 5)[0])
            self.assertEqual(os.read(ready, 1), b'1')
            return False

        try:
            with patch.object(recovery, '_remove_tree', fork_and_skip):
                probe = recovery.reserve(self.parent)
            probe.close()
            self.assertIsNotNone(pid)
            self.assertTrue(marker.exists())
            with recovery.reserve(self.parent):
                self.assertFalse(path.exists())
        finally:
            os.close(reader)
            os.close(writer)
            os.close(ready)
            os.close(notify)
            if pid:
                os.waitpid(pid, 0)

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
