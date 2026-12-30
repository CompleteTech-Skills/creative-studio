"""Offline host-side tests for the persistent Blender worker protocol."""
from pathlib import Path
import io
import threading
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from blender_worker_pool import LaunchConfig, WorkerPool


_CHILD = r'''import json, os, sys, time
mode = sys.argv[1]
marker = sys.argv[2] if len(sys.argv) > 2 else None
if mode in ("oversized-once", "stall-once") and marker and os.path.exists(marker):
    mode = "normal"
elif mode in ("oversized-once", "stall-once") and marker:
    open(marker, "w").close()
    mode = "oversized" if mode == "oversized-once" else "stall"
for raw in sys.stdin.buffer:
    request = json.loads(raw)
    if mode == "stall":
        time.sleep(5)
    if request["command"] == "shutdown":
        reply = {"id": request["id"], "ok": True, "pid": os.getpid()}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        break
    reply = {"id": request["id"], "command": request["command"],
             "payload": request.get("payload", {}), "pid": os.getpid()}
    if mode == "stale":
        reply["id"] = "stale-request-id"
    if mode == "oversized":
        reply["padding"] = "x" * 4096
    encoded = (json.dumps(reply) + "\n").encode()
    if mode == "split":
        midpoint = max(1, len(encoded) // 2)
        sys.stdout.buffer.write(encoded[:midpoint])
        sys.stdout.buffer.flush()
        time.sleep(0.02)
        sys.stdout.buffer.write(encoded[midpoint:])
    else:
        sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
'''


class BlenderWorkerPoolTests(unittest.TestCase):
    def pool(self, mode='normal', marker=None, **kwargs):
        argv = (sys.executable, '-u', '-c', _CHILD, mode) + ((str(marker),) if marker else ())
        launch = LaunchConfig(argv=argv)
        return WorkerPool(launch, request_timeout=kwargs.pop('request_timeout', 1),
                          max_line_bytes=kwargs.pop('max_line_bytes', 1024), **kwargs)

    def test_reuses_child_and_reads_reply_split_across_chunks(self):
        with self.pool('split') as pool:
            first = pool.request('ping', {'tag': 'one'})
            second = pool.request('render_frame', {'frame': 7})
            self.assertEqual(first['command'], 'ping')
            self.assertEqual(first['payload'], {'tag': 'one'})
            self.assertEqual(first['pid'], second['pid'])

    def test_only_allowlisted_commands_are_accepted(self):
        pool = self.pool()
        self.addCleanup(pool.close)
        for command in ('exec', 'eval', '__import__', ''):
            with self.subTest(command=command), self.assertRaises((ValueError, RuntimeError)):
                pool.request(command, {'code': 'raise SystemExit'})
        self.assertEqual(pool.request('ping')['command'], 'ping')

    def test_task_data_cannot_replace_trusted_launch_configuration(self):
        launch = LaunchConfig(argv=(sys.executable, '-u', '-c', _CHILD, 'normal'))
        pool = WorkerPool(launch, request_timeout=1, max_line_bytes=1024)
        self.addCleanup(pool.close)
        reply = pool.request('ping', {'argv': ['/not/a/worker'], 'mode': 'oversized'})
        self.assertEqual(reply['command'], 'ping')
        self.assertEqual(reply['payload']['argv'], ['/not/a/worker'])
        self.assertEqual(reply['payload']['mode'], 'oversized')

    def test_oversized_reply_stops_worker_and_next_request_starts_fresh_child(self):
        marker = Path(self.id().replace('.', '_') + '.marker')
        try:
            marker.unlink()
        except FileNotFoundError:
            pass
        self.addCleanup(lambda: marker.unlink(missing_ok=True))
        pool = self.pool('oversized-once', marker=marker, max_line_bytes=256)
        self.addCleanup(pool.close)
        with self.assertRaises((ValueError, RuntimeError)):
            pool.request('ping')
        self.assertIsNone(pool._process)
        # The trusted command is relaunched; the fresh child has no prior scene.
        reply = pool.request('ping')
        self.assertEqual(reply['command'], 'ping')

    def test_stale_reply_id_stops_worker(self):
        pool = self.pool('stale')
        self.addCleanup(pool.close)
        with self.assertRaises((ValueError, RuntimeError)):
            pool.request('ping')
        self.assertIsNone(pool._process)

    def test_stalled_request_times_out_and_pool_can_relaunch(self):
        marker = Path(self.id().replace('.', '_') + '.marker')
        try:
            marker.unlink()
        except FileNotFoundError:
            pass
        self.addCleanup(lambda: marker.unlink(missing_ok=True))
        pool = self.pool('stall-once', marker=marker, request_timeout=0.1)
        self.addCleanup(pool.close)
        with self.assertRaises((TimeoutError, RuntimeError, ValueError)):
            pool.request('ping')
        self.assertEqual(pool.request('ping')['command'], 'ping')

    def test_old_readers_cannot_contaminate_restarted_worker(self):
        release = threading.Event()

        class DelayedStream:
            def __init__(self, data):
                self.data = data

            def read(self, size):
                if not release.wait(2):
                    raise OSError('reader was not released')
                result, self.data = self.data[:size], self.data[size:]
                return result

            def close(self):
                pass  # Model a descendant that still holds the pipe open.

        class OldProcess:
            def __init__(self):
                self.stdin = io.BytesIO()
                self.stdout = DelayedStream(b'stale reply\n')
                self.stderr = DelayedStream(b'old diagnostic')
                self.returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -1

            def wait(self, timeout=None):
                return self.returncode

        pool = self.pool()
        self.addCleanup(pool.close)
        self.addCleanup(release.set)
        threads = []
        original_start = threading.Thread.start

        def capture_start(thread):
            threads.append(thread)
            original_start(thread)

        with patch('blender_worker_pool.subprocess.Popen', return_value=OldProcess()), \
             patch.object(threading.Thread, 'start', capture_start):
            pool._start()
        old_readers = threads[:]
        pool._stop()
        pool._start()
        release.set()
        for reader in old_readers:
            reader.join(2)
            self.assertFalse(reader.is_alive())
        self.assertTrue(pool._lines.empty())
        self.assertEqual(pool._diagnostic(), '')
        self.assertEqual(pool.request('ping')['command'], 'ping')

    def test_close_sends_shutdown_and_reaps_child(self):
        pool = self.pool()
        reply = pool.request('ping')
        process = pool._process
        pool.close()
        self.assertIsNotNone(process.poll())
        self.assertEqual(process.returncode, 0)
        self.assertIsNone(pool._process)

    def test_context_exit_reaps_child(self):
        with self.pool() as pool:
            pool.request('ping')
            process = pool._process
        self.assertIsNotNone(process.poll())
        self.assertEqual(process.returncode, 0)
        self.assertIsNone(pool._process)


if __name__ == '__main__':
    unittest.main()
