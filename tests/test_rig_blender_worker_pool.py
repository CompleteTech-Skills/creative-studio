"""Offline host-side tests for the persistent Blender worker protocol."""
from pathlib import Path
import io
import json
import os
import subprocess
import tempfile
import threading
import sys
import time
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


_POOL_CHILD = r'''import json, os, sys, time
mode, event_path = sys.argv[1:3]
scene = None
held = []
def event(kind, value):
    with open(event_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "value": value, "pid": os.getpid()}) + "\n")
for raw in sys.stdin.buffer:
    request = json.loads(raw)
    command, payload = request["command"], request.get("payload", {})
    if command == "shutdown":
        reply = {"id": request["id"], "ok": True}
        sys.stdout.write(json.dumps(reply) + "\n"); sys.stdout.flush(); break
    if command == "load_scene" and payload.get("fail"):
        reply = {"id": request["id"], "ok": False}
        sys.stdout.write(json.dumps(reply) + "\n"); sys.stdout.flush(); continue
    if command == "load_scene":
        scene = payload.get("scene")
    if command == "render_frame":
        if mode == "busy":
            event("start", payload.get("tag")); time.sleep(payload.get("delay", .2)); event("end", payload.get("tag"))
        if mode == "memory" and payload.get("grow"):
            held.append(bytearray(payload["grow"]))
            time.sleep(.08)
        payload["loaded_scene"] = scene
    reply = {"id": request["id"], "ok": True, "command": command,
             "payload": payload, "pid": os.getpid()}
    sys.stdout.write(json.dumps(reply) + "\n"); sys.stdout.flush()
'''


class BlenderWorkerPoolTests(unittest.TestCase):
    def pool(self, mode='normal', marker=None, **kwargs):
        argv = (sys.executable, '-u', '-c', _CHILD, mode) + ((str(marker),) if marker else ())
        launch = LaunchConfig(argv=argv)
        return WorkerPool(launch, request_timeout=kwargs.pop('request_timeout', 1),
                          max_line_bytes=kwargs.pop('max_line_bytes', 1024), **kwargs)

    def pool_with_events(self, directory, mode='busy', **kwargs):
        events = Path(directory) / 'events.jsonl'
        argv = (sys.executable, '-u', '-c', _POOL_CHILD, mode, str(events))
        return WorkerPool(LaunchConfig(argv=argv), request_timeout=1,
                          max_line_bytes=1024, **kwargs), events

    @staticmethod
    def read_events(path):
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_worker_count_is_concurrency_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, events = self.pool_with_events(directory, worker_count=2, max_queue_size=4)
            self.addCleanup(pool.close)
            failures = []
            def send(tag):
                try:
                    pool.request('render_frame', {'tag': tag, 'delay': .15}, timeout=2)
                except BaseException as exc:
                    failures.append(exc)
            threads = [threading.Thread(target=send, args=(str(i),)) for i in range(5)]
            for thread in threads: thread.start()
            for thread in threads: thread.join(3)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(failures, [])
            active = maximum = 0
            for item in self.read_events(events):
                active += 1 if item['kind'] == 'start' else -1
                maximum = max(maximum, active)
            self.assertEqual(maximum, 2)
            self.assertEqual(active, 0)

    def test_scene_keys_keep_loaded_scenes_on_their_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _events = self.pool_with_events(directory, worker_count=2, max_queue_size=2)
            self.addCleanup(pool.close)
            first = pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            second = pool.request('load_scene', {'scene': 'blue'}, scene_key='blue')
            red = pool.request('render_frame', {}, scene_key='red')
            blue = pool.request('render_frame', {}, scene_key='blue')
            self.assertEqual(red['payload']['loaded_scene'], 'red')
            self.assertEqual(blue['payload']['loaded_scene'], 'blue')
            self.assertNotEqual(first['pid'], second['pid'])

    def test_replaced_and_unknown_scene_keys_cannot_render(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _ = self.pool_with_events(directory)
            self.addCleanup(pool.close)
            pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            pool.request('load_scene', {'scene': 'blue'}, scene_key='blue')
            for key in ('red', 'green'):
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'scene.*load'):
                    pool.request('render_frame', {}, scene_key=key)
            self.assertEqual(pool.request('render_frame', {}, scene_key='blue')['payload']['loaded_scene'], 'blue')
            pool.request('load_scene', {'scene': 'unkeyed'})
            with self.assertRaisesRegex(RuntimeError, 'scene.*load'):
                pool.request('render_frame', {}, scene_key='blue')

    def test_failed_load_invalidates_both_old_and_requested_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _ = self.pool_with_events(directory)
            self.addCleanup(pool.close)
            pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            self.assertFalse(pool.request('load_scene', {'scene': 'blue', 'fail': True}, scene_key='blue')['ok'])
            for key in ('red', 'blue'):
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'scene.*load'):
                    pool.request('render_frame', {}, scene_key=key)
            pool.request('load_scene', {'scene': 'blue'}, scene_key='blue')
            self.assertEqual(pool.request('render_frame', {}, scene_key='blue')['payload']['loaded_scene'], 'blue')
            self.assertFalse(pool.request('load_scene', {'fail': True}, scene_key='blue')['ok'])
            with self.assertRaisesRegex(RuntimeError, 'scene.*load'):
                pool.request('render_frame', {}, scene_key='blue')

    def test_idle_worker_exit_requires_scene_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _ = self.pool_with_events(directory)
            self.addCleanup(pool.close)
            pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            process = pool._process
            process.kill()
            process.wait(timeout=2)
            with self.assertRaisesRegex(RuntimeError, 'scene.*load'):
                pool.request('render_frame', {}, scene_key='red')
            pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            self.assertEqual(pool.request('render_frame', {}, scene_key='red')['payload']['loaded_scene'], 'red')

    def test_waiting_render_rechecks_scene_after_another_load(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _ = self.pool_with_events(directory, max_queue_size=2)
            self.addCleanup(pool.close)
            pool.request('load_scene', {'scene': 'red'}, scene_key='red')
            looked_up = threading.Event()
            class Owners(dict):
                def get(self, key, default=None):
                    result = super().get(key, default)
                    if threading.current_thread().name == 'waiting-render':
                        looked_up.set()
                    return result
            pool._scene_owners = Owners(pool._scene_owners)
            result = []
            def render():
                try:
                    result.append(pool.request('render_frame', {}, scene_key='red'))
                except Exception as exc:
                    result.append(exc)
            with pool._workers[0]._lock:
                thread = threading.Thread(target=render, name='waiting-render')
                thread.start()
                self.assertTrue(looked_up.wait(1))
                pool.request('load_scene', {'scene': 'blue'}, scene_key='blue')
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(result), 1)
            self.assertIsInstance(result[0], RuntimeError)

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'resident memory tracking requires Linux procfs')
    def test_resident_growth_retires_worker_and_cancels_active_request(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, _events = self.pool_with_events(directory, mode='memory',
                                                  max_resident_bytes=32 * 1024 * 1024)
            self.addCleanup(pool.close)
            pool.request('load_scene', {'scene': 'old'}, scene_key='scene')
            with self.assertRaisesRegex(RuntimeError, 'memory|resident|retir'):
                pool.request('render_frame', {'grow': 64 * 1024 * 1024}, scene_key='scene')
            with self.assertRaisesRegex(RuntimeError, 'scene|load'):
                pool.request('render_frame', {}, scene_key='scene')
            pool.request('load_scene', {'scene': 'fresh'}, scene_key='scene')
            replacement = pool.request('render_frame', {}, scene_key='scene')
            self.assertEqual(replacement['payload']['loaded_scene'], 'fresh')

    def test_queued_request_deadline_expires_without_running(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, events = self.pool_with_events(directory, worker_count=1, max_queue_size=2)
            self.addCleanup(pool.close)
            first_result = []
            first = threading.Thread(target=lambda: first_result.append(
                pool.request('render_frame', {'tag': 'long', 'delay': .3}, timeout=1)))
            first.start()
            deadline = time.monotonic() + 1
            while not any(e['kind'] == 'start' for e in self.read_events(events)) and time.monotonic() < deadline:
                time.sleep(.005)
            with self.assertRaises(TimeoutError):
                pool.request('render_frame', {'tag': 'expires'}, timeout=.05)
            first.join(2)
            self.assertEqual(len(first_result), 1)
            self.assertNotIn('expires', [e['value'] for e in self.read_events(events)])

    def test_shutdown_while_busy_cancels_active_request_and_reaps_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, events = self.pool_with_events(directory, worker_count=1, max_queue_size=2)
            outcome = []
            thread = threading.Thread(target=lambda: self._capture_request(
                outcome, pool, {'tag': 'busy', 'delay': 2}, 3))
            thread.start()
            deadline = time.monotonic() + 1
            while not any(e['kind'] == 'start' for e in self.read_events(events)) and time.monotonic() < deadline:
                time.sleep(.005)
            pool.close()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(outcome), 1)
            self.assertIsInstance(outcome[0], RuntimeError)
            self.assertIsNone(pool._process)

    def test_shutdown_rejects_request_already_waiting_for_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            pool, events = self.pool_with_events(directory, worker_count=1, max_queue_size=1)
            self.addCleanup(pool.close)
            worker = pool._workers[0]
            original_lock = worker._lock
            waiting = threading.Event()
            acquired = threading.Event()

            class ObservedLock:
                def acquire(self, *args, **kwargs):
                    queued = threading.current_thread().name == 'queued-render'
                    if queued:
                        waiting.set()
                    result = original_lock.acquire(*args, **kwargs)
                    if queued and result:
                        acquired.set()
                    return result

                def release(self):
                    original_lock.release()

                def __enter__(self):
                    self.acquire()
                    return self

                def __exit__(self, *args):
                    self.release()

            worker._lock = ObservedLock()
            active_outcome, queued_outcome = [], []
            active = threading.Thread(target=self._capture_request,
                                      args=(active_outcome, pool, {'tag': 'busy', 'delay': 8}, 10))
            active.start()
            deadline = time.monotonic() + 2
            while not self.read_events(events) and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertTrue(self.read_events(events))
            queued = threading.Thread(name='queued-render', target=self._capture_request,
                                      args=(queued_outcome, pool, {'tag': 'queued', 'delay': 4}, 6))
            queued.start()
            self.assertTrue(waiting.wait(2))
            original_close = worker.close

            def close_after_queued_acquires():
                acquired.wait(2)
                original_close()

            with patch.object(worker, 'close', side_effect=close_after_queued_acquires), \
                    patch('blender_worker_pool.subprocess.Popen', wraps=subprocess.Popen) as popen:
                closer = threading.Thread(target=pool.close)
                closer.start()
                closer.join(3)
                finished_promptly = not closer.is_alive()
                queued.join(7)
                closer.join(3)
                self.assertTrue(finished_promptly, 'close waited for the queued render')
                self.assertEqual(popen.call_count, 0)
            active.join(2)
            self.assertFalse(active.is_alive())
            self.assertFalse(queued.is_alive())
            self.assertFalse(closer.is_alive())
            self.assertEqual(len(active_outcome), 1)
            self.assertIsInstance(active_outcome[0], RuntimeError)
            self.assertEqual(len(queued_outcome), 1)
            self.assertIsInstance(queued_outcome[0], RuntimeError)
            self.assertIn('closed', str(queued_outcome[0]))
            self.assertEqual([event['value'] for event in self.read_events(events)], ['busy'])

    @staticmethod
    def _capture_request(outcome, pool, payload, timeout):
        try:
            outcome.append(pool.request('render_frame', payload, timeout=timeout))
        except BaseException as exc:
            outcome.append(exc)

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
