"""Host-side client for a persistent, bounded JSON-lines worker."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from typing import Mapping, Sequence


_COMMANDS = frozenset({'ping', 'load_scene', 'render_frame', 'eval_geonodes', 'shutdown'})


@dataclass(frozen=True)
class LaunchConfig:
    """Trusted process launch settings, kept separate from per-request data."""

    argv: Sequence[str]
    cwd: str | os.PathLike | None = None
    env: Mapping[str, str] | None = None

    def __post_init__(self):
        if isinstance(self.argv, (str, bytes)) or not self.argv:
            raise ValueError('argv must be a non-empty sequence of arguments')
        if any(not isinstance(arg, str) or not arg for arg in self.argv):
            raise ValueError('launch arguments must be non-empty strings')
        object.__setattr__(self, 'argv', tuple(self.argv))
        if self.env is not None:
            object.__setattr__(self, 'env', dict(self.env))


class _Worker:
    """Manage one serialized persistent worker, restarting it after protocol failure."""

    def __init__(self, launch: LaunchConfig, *, request_timeout: float = 30.0,
                 max_line_bytes: int = 1024 * 1024, diagnostic_bytes: int = 4096,
                 max_resident_bytes: int | None = None):
        if not isinstance(launch, LaunchConfig):
            raise TypeError('launch must be a LaunchConfig')
        if (request_timeout <= 0 or max_line_bytes < 1 or diagnostic_bytes < 0
                or (max_resident_bytes is not None and max_resident_bytes < 1)):
            raise ValueError('timeouts and line limits must be positive')
        self.launch = launch
        self.request_timeout = float(request_timeout)
        self.max_line_bytes = int(max_line_bytes)
        self.diagnostic_bytes = int(diagnostic_bytes)
        self.max_resident_bytes = max_resident_bytes
        self.generation = 0
        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._stderr = bytearray()
        self._stderr_lock = threading.Lock()
        self._lock = threading.RLock()
        self._closed = False

    def _start(self):
        if self._closed:
            raise RuntimeError('worker pool is closed')
        if self._process is not None:
            if self._process.poll() is None:
                return
            self._stop()
        process = subprocess.Popen(self.launch.argv, cwd=self.launch.cwd, env=self.launch.env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, bufsize=0)
        self._process = process
        self.generation += 1
        lines = self._lines = queue.Queue()
        stderr = self._stderr = bytearray()
        stderr_lock = self._stderr_lock = threading.Lock()
        threading.Thread(target=self._read_stdout, args=(process, lines), daemon=True).start()
        threading.Thread(target=self._read_stderr,
                         args=(process, stderr, stderr_lock), daemon=True).start()

    def _read_stdout(self, process, lines):
        pending = bytearray()
        try:
            while True:
                chunk = process.stdout.read(1)
                if not chunk:
                    break
                if chunk == b'\n':
                    lines.put(bytes(pending))
                    pending.clear()
                else:
                    pending.extend(chunk)
                    if len(pending) > self.max_line_bytes:
                        lines.put(ValueError('worker reply exceeds line limit'))
                        return
            if pending:
                lines.put(ValueError('worker reply ended without newline'))
        except (OSError, ValueError) as exc:
            lines.put(RuntimeError(f'worker output failed: {exc}'))
        finally:
            lines.put(None)

    def _read_stderr(self, process, stderr, stderr_lock):
        try:
            while True:
                chunk = process.stderr.read(1024)
                if not chunk:
                    return
                with stderr_lock:
                    if self.diagnostic_bytes:
                        stderr.extend(chunk)
                        if len(stderr) > self.diagnostic_bytes:
                            del stderr[:-self.diagnostic_bytes]
        except (OSError, ValueError):
            pass

    def _diagnostic(self):
        with self._stderr_lock:
            return bytes(self._stderr).decode('utf-8', 'replace')

    def _stop(self):
        process, self._process = self._process, None
        if process is None:
            return
        # Any scene loaded in this child is invalid from this point onward.
        self.generation += 1
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except (OSError, ValueError, AttributeError):
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            process.wait()

    def resident_bytes(self):
        """Return process RSS bytes when Linux procfs provides it, otherwise None."""
        process = self._process
        if process is None or not os.path.exists('/proc'):
            return None
        try:
            with open(f'/proc/{process.pid}/status', encoding='ascii') as stream:
                for line in stream:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None

    def request(self, command: str, payload=None, *, timeout: float | None = None):
        """Send one allowlisted request and return its matching JSON object."""
        if command not in _COMMANDS:
            raise ValueError('unsupported worker command')
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise ValueError('payload must be a JSON object')
        duration = self.request_timeout if timeout is None else float(timeout)
        if duration <= 0:
            raise ValueError('timeout must be positive')
        deadline = time.monotonic() + duration
        with self._lock:
            if time.monotonic() >= deadline:
                raise TimeoutError('worker request deadline expired while waiting for worker')
            self._start()
            process = self._process
            request_id = uuid.uuid4().hex
            data = json.dumps({'id': request_id, 'command': command, 'payload': payload},
                              separators=(',', ':'), ensure_ascii=False).encode('utf-8') + b'\n'
            if len(data) > self.max_line_bytes:
                raise ValueError('worker request exceeds line limit')
            written = threading.Event()
            write_error = []

            def write_request():
                try:
                    process.stdin.write(data)
                    process.stdin.flush()
                except (OSError, ValueError, BrokenPipeError) as exc:
                    write_error.append(exc)
                finally:
                    written.set()

            threading.Thread(target=write_request, daemon=True).start()
            if not written.wait(max(0, deadline - time.monotonic())):
                self._stop()
                raise TimeoutError('worker request write timed out')
            if write_error:
                diagnostic = self._diagnostic()
                self._stop()
                raise RuntimeError(f'worker request write failed: {diagnostic}') from write_error[0]
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    diagnostic = self._diagnostic()
                    self._stop()
                    raise TimeoutError(f'worker request timed out: {diagnostic}')
                try:
                    item = self._lines.get(timeout=min(remaining, 0.02))
                except queue.Empty:
                    resident = self.resident_bytes()
                    if (self.max_resident_bytes is not None and resident is not None
                            and resident > self.max_resident_bytes):
                        self._stop()
                        raise RuntimeError(
                            f'worker exceeded resident memory cap ({resident} > {self.max_resident_bytes}); '
                            'active request cancelled and worker recycled; reload the scene')
                    continue
                break
            if item is None:
                diagnostic = self._diagnostic()
                self._stop()
                raise RuntimeError(f'worker exited before replying: {diagnostic}')
            if isinstance(item, BaseException):
                self._stop()
                raise item
            try:
                reply = json.loads(item.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._stop()
                raise ValueError('worker returned malformed JSON') from exc
            if not isinstance(reply, dict) or reply.get('id') != request_id:
                self._stop()
                raise ValueError('worker reply has an invalid or stale request id')
            if command != 'shutdown' and self.max_resident_bytes is not None:
                resident = self.resident_bytes()
                if resident is not None and resident > self.max_resident_bytes:
                    self._stop()
                    raise RuntimeError(
                        f'worker exceeded resident memory cap ({resident} > {self.max_resident_bytes}); '
                        'request cancelled and worker recycled; reload the scene')
            return reply

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._process is not None and self._process.poll() is None:
                try:
                    self.request('shutdown')
                except (RuntimeError, ValueError, TimeoutError):
                    pass
                else:
                    try:
                        self._process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            self._stop()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('worker pool is closed')
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()
        return False


class WorkerPool:
    """Bounded pool with scene affinity, one request per worker and bounded waiting.

    Resident memory caps are enforced only when Linux procfs can report each
    worker's RSS. ``memory_enforcement_available`` exposes that limitation.
    """

    def __init__(self, launch: LaunchConfig, *, worker_count: int = 1,
                 max_queue_size: int = 16, request_timeout: float = 30.0,
                 max_line_bytes: int = 1024 * 1024, diagnostic_bytes: int = 4096,
                 max_resident_bytes: int | None = None):
        if worker_count < 1 or max_queue_size < 0:
            raise ValueError('worker_count must be positive and max_queue_size non-negative')
        self.request_timeout = float(request_timeout)
        self._workers = [_Worker(launch, request_timeout=request_timeout,
                                 max_line_bytes=max_line_bytes, diagnostic_bytes=diagnostic_bytes,
                                 max_resident_bytes=max_resident_bytes)
                         for _ in range(worker_count)]
        self._slots = threading.BoundedSemaphore(worker_count + max_queue_size)
        self._scene_owners: dict[str, tuple[int, int]] = {}
        self._scene_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._next = 0
        self._closed = False

    @property
    def _process(self):
        return self._workers[0]._process

    @property
    def memory_enforcement_available(self):
        """Whether this host can sample worker RSS through Linux procfs."""
        return os.path.isfile('/proc/self/status')

    @property
    def _lines(self):
        return self._workers[0]._lines

    def _start(self):
        return self._workers[0]._start()

    def _stop(self):
        return self._workers[0]._stop()

    def _diagnostic(self):
        return self._workers[0]._diagnostic()

    def request(self, command: str, payload=None, *, timeout: float | None = None,
                scene_key: str | None = None):
        if self._closed:
            raise RuntimeError('worker pool is closed')
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise ValueError('payload must be a JSON object')
        duration = self.request_timeout if timeout is None else float(timeout)
        if duration <= 0:
            raise ValueError('timeout must be positive')
        deadline = time.monotonic() + duration
        if not self._slots.acquire(timeout=duration):
            raise TimeoutError('worker pool wait queue deadline expired')
        try:
            key = scene_key if scene_key is not None else (
                payload.get('scene_key') if command == 'load_scene' else None)
            if key is not None:
                key = str(key)
            with self._scene_lock:
                owner = self._scene_owners.get(key) if key is not None else None
            if owner:
                index, generation = owner
                worker = self._workers[index]
            else:
                if key is not None and command != 'load_scene':
                    raise RuntimeError('scene not loaded; load the scene again')
                with self._dispatch_lock:
                    index = self._next
                    self._next = (self._next + 1) % len(self._workers)
                worker = self._workers[index]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('worker pool wait queue deadline expired')
            if not worker._lock.acquire(timeout=remaining):
                raise TimeoutError('worker pool wait queue deadline expired')
            try:
                if self._closed:
                    raise RuntimeError('worker pool is closed')
                # Reserve this worker within the queue deadline. Its RLock lets
                # the existing serialized request path retain ownership.
                if command != 'load_scene' and key is not None:
                    worker._start()
                    with self._scene_lock:
                        current = self._scene_owners.get(key)
                        if current != owner or worker.generation != generation:
                            if current == owner:
                                self._scene_owners.pop(key, None)
                            raise RuntimeError('scene worker was recycled or replaced; load the scene again')
                if command == 'load_scene':
                    # A load may replace the current scene even if it fails.
                    with self._scene_lock:
                        self._scene_owners = {
                            k: v for k, v in self._scene_owners.items()
                            if v[0] != index and k != key
                        }
                reply = worker.request(command, payload, timeout=max(0.001, deadline - time.monotonic()))
                if command == 'load_scene' and key is not None:
                    with self._scene_lock:
                        if reply.get('ok') is True:
                            self._scene_owners[key] = (index, worker.generation)
                        else:
                            self._scene_owners.pop(key, None)
            finally:
                worker._lock.release()
            return reply
        finally:
            self._slots.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for worker in self._workers:
            if worker._process is not None and worker._process.poll() is None:
                # Stop active work immediately; close() below still performs the
                # protocol shutdown for idle workers and reaps every child.
                if not worker._lock.acquire(blocking=False):
                    worker._stop()
                else:
                    worker._lock.release()
            worker.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError('worker pool is closed')
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()
        return False
