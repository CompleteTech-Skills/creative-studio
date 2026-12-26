"""Keep headless Blender processes warm and send them bounded JSON-lines tasks.

The host half (``BlenderWorkerPool``) needs only the standard library. The worker
half runs when Blender executes this same file. Requests name one of five fixed
commands with checked parameters; no request can carry code. Everything travels
over the worker's own stdin and stdout pipes, never a socket.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import selectors
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))    # Blender does not add a script's directory.
from atomic_publish import _rename_no_replace
from rig_errors import RigError, decode_json, require

PROTOCOL = 1
MAX_LINE_BYTES = 64 * 1024          # One request or reply, newline included.
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_PNG_BYTES = 1024 ** 3
MAX_WORKERS = 32
MAX_FRAME = 1048574                 # Blender's own frame limit.
POLL_SECONDS = .05
SHUTDOWN_SECONDS = 10


class WorkerFault(RigError):
    """The worker itself failed. It was stopped and replaced; the task was not retried."""


def _error(code, message, **details):
    return RigError('BLENDER_POOL_' + code, message, stage='blender-pool', **details)


def _check(condition, code, message, **details):
    require(condition, 'BLENDER_POOL_' + code, message, stage='blender-pool', **details)


# --- Protocol, shared by both halves -------------------------------------------------

def _text(value):
    try:
        return type(value) is str and 0 < len(value.encode('utf-8')) <= 4096 and '\0' not in value
    except UnicodeError:
        return False


def _path(suffix):
    return lambda value: _text(value) and os.path.isabs(value) and value.lower().endswith(suffix)


def _name(value):
    return _text(value) and len(value) <= 255


def _integer(low, high):
    return lambda value: type(value) is int and low <= value <= high


def _frame(value):
    return type(value) in (int, float) and abs(value) <= MAX_FRAME       # Also false for NaN.


# command -> parameter -> (check, required). Nothing outside this table is accepted.
COMMANDS = {
    'ping': {},
    'load_scene': {'path': (_path('.blend'), True)},
    'render_frame': {'output': (_path('.png'), True), 'frame': (_frame, True),
                     'width': (_integer(1, 16384), False), 'height': (_integer(1, 16384), False),
                     'samples': (_integer(1, 65536), False), 'camera': (_name, False)},
    'eval_geonodes': {'object': (_name, True), 'frame': (_frame, True)},
    'shutdown': {},
}


def validate_request(command, params):
    _check(type(command) is str and command in COMMANDS, 'COMMAND', 'Command is not in the fixed allowlist.')
    allowed = COMMANDS[command]
    _check(type(params) is dict and set(params) <= set(allowed), 'PARAMS', 'Unknown parameter for ' + command + '.')
    for name, (check, required) in allowed.items():
        _check(check(params[name]) if name in params else not required, 'PARAMS',
               f'{command} parameter {name} is missing or invalid.')
    _check(('width' in params) == ('height' in params), 'PARAMS', 'Give both width and height, or neither.')


def _encode(message):
    line = json.dumps(message, separators=(',', ':'), allow_nan=False).encode('ascii') + b'\n'
    _check(len(line) <= MAX_LINE_BYTES, 'LIMIT', 'Protocol line exceeds its byte bound.')
    return line


def serve(requests, replies, handlers, hello):
    """Answer requests in order until shutdown or end of input.

    A malformed line gets an error reply. An overlong or cut-off line ends the
    worker instead, because the start of the next request is then unknown.
    """
    def send(message):
        replies.write(_encode(message))
        replies.flush()

    replies.write(b'\n')            # End any partial line that a native banner left behind.
    send(hello)
    while line := requests.readline(MAX_LINE_BYTES):
        _check(line.endswith(b'\n'), 'LIMIT', 'Request line is truncated or exceeds its byte bound.')
        identifier = command = None
        try:
            message = decode_json(line)
            _check(type(message) is dict and set(message) == {'id', 'command', 'params'}
                   and type(message['id']) is int, 'REQUEST', 'A request holds exactly id, command and params.')
            identifier = message['id']
            validate_request(message['command'], message['params'])
            command = message['command']
            result = {} if command in ('ping', 'shutdown') else handlers[command](**message['params'])
            send(dict(id=identifier, ok=True, result=result))
        except RigError as exc:
            send(dict(id=identifier, ok=False, error=dict(code=exc.report['code'], message=str(exc)[:2000])))
        except Exception as exc:    # Blender reports a failed operation as an ordinary exception.
            send(dict(id=identifier, ok=False, error=dict(
                code='BLENDER_POOL_TASK', message=f'{type(exc).__name__}: {exc}'[:2000])))
        if command == 'shutdown':
            return


# --- Worker half, inside Blender ------------------------------------------------------

class BlenderScene:
    """The three scene commands. Every task sets all the state that a request can change."""

    def __init__(self, bpy):
        self.bpy = bpy
        self.defaults = None

    def load_scene(self, path):
        bpy, self.defaults = self.bpy, None
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
        self._admit()
        scene = bpy.context.scene
        self.defaults = dict(width=scene.render.resolution_x, height=scene.render.resolution_y,
                             percentage=scene.render.resolution_percentage, camera=scene.camera and scene.camera.name,
                             samples=self._samples(scene))
        return dict(scene=scene.name, engine=scene.render.engine, frame_start=scene.frame_start,
                    frame_end=scene.frame_end, camera=self.defaults['camera'])

    def _admit(self):
        """Refuse scenes that run code or read other files, and drop extra file outputs."""
        data = self.bpy.data
        external = [*data.libraries, *data.cache_files, *data.movieclips,
                    *(image for image in data.images
                      if image.source in ('FILE', 'SEQUENCE', 'MOVIE', 'TILED') and not image.packed_files),
                    *(item for item in (*data.sounds, *data.volumes) if item.filepath and not item.packed_file),
                    *(font for font in data.fonts if font.filepath != '<builtin>' and not font.packed_file)]
        _check(not external, 'EXTERNAL', 'Pack textures and make linked data local, because a warm worker cannot '
               'see later changes to other files: ' + ', '.join(item.name for item in external[:8]))
        trees = [*data.node_groups, *(owner.node_tree for owner in
                 (*data.scenes, *data.materials, *data.worlds, *data.lights) if owner.node_tree)]
        for tree in trees:
            for node in list(tree.nodes):
                _check(node.bl_idname != 'ShaderNodeScript', 'SCRIPT', 'Remove OSL script nodes from the scene.')
                _check(not node.bl_idname.startswith('GeometryNodeImport'), 'EXTERNAL',
                       'Remove file import nodes from the scene.')
                if node.bl_idname == 'CompositorNodeOutputFile':
                    tree.nodes.remove(node)     # In memory only; the .blend is never saved.
        for scene in data.scenes:
            _check(not scene.render.use_freestyle or all(layer.freestyle_settings.mode != 'SCRIPT'
                                                         for layer in scene.view_layers),
                   'SCRIPT', 'Freestyle Python script mode is not supported.')
            scene.render.use_sequencer = False  # Strips read external media; this renders the 3D scene.

    @staticmethod
    def _samples(scene, value=None):
        owner, name = {'CYCLES': (getattr(scene, 'cycles', None), 'samples'),
                       'BLENDER_EEVEE_NEXT': (scene.eevee, 'taa_render_samples')}.get(scene.render.engine, (None, None))
        if value is not None:
            _check(owner is not None, 'PARAMS', 'This render engine has no sample count.')
            setattr(owner, name, value)
        return getattr(owner, name) if owner is not None else None

    def _prepare(self, frame, width=None, height=None, samples=None, camera=None):
        _check(self.defaults is not None, 'SCENE', 'Load a scene first.')
        scene, defaults = self.bpy.context.scene, self.defaults
        name = camera or defaults['camera']
        chosen = self.bpy.data.objects.get(name) if name else None
        _check(camera is None or (chosen is not None and chosen.type == 'CAMERA' and chosen.name in scene.objects),
               'CAMERA', 'The scene has no such camera.')
        scene.camera = chosen
        scene.render.resolution_x, scene.render.resolution_y = width or defaults['width'], height or defaults['height']
        scene.render.resolution_percentage = 100 if width else defaults['percentage']
        self._samples(scene, samples or defaults['samples'])
        whole = math.floor(frame)
        scene.frame_set(whole, subframe=frame - whole)
        return scene

    def render_frame(self, output, frame, **settings):
        scene = self._prepare(frame, **settings)
        _check(scene.camera is not None, 'CAMERA', 'The scene has no active camera.')
        render = scene.render
        _check(not render.use_multiview, 'RENDER', 'Turn off stereoscopy: one task writes one picture.')
        render.filepath, render.use_file_extension = output, True
        render.image_settings.file_format = 'PNG'
        render.image_settings.color_mode, render.image_settings.color_depth = 'RGBA', '8'
        _check(self.bpy.ops.render.render(write_still=True) == {'FINISHED'}, 'RENDER', 'Blender did not finish the frame.')
        return dict(frame=frame, engine=render.engine, samples=self._samples(scene), camera=scene.camera.name)

    def eval_geonodes(self, object, frame):
        import numpy as np
        scene = self._prepare(frame)
        source = scene.objects.get(object)
        _check(source is not None and any(modifier.type == 'NODES' and modifier.node_group for modifier in source.modifiers),
               'OBJECT', 'The scene has no such object with a Geometry Nodes modifier.')
        depsgraph = self.bpy.context.evaluated_depsgraph_get()
        evaluated = source.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            positions = np.empty(len(mesh.vertices) * 3, np.float32)
            corners = np.empty(len(mesh.loops), np.int32)
            sizes = np.empty(len(mesh.polygons), np.int32)
            mesh.vertices.foreach_get('co', positions)
            mesh.loops.foreach_get('vertex_index', corners)
            mesh.polygons.foreach_get('loop_total', sizes)
            result = dict(frame=frame, vertices=len(mesh.vertices), edges=len(mesh.edges), polygons=len(mesh.polygons),
                          triangles=len(mesh.loop_triangles), bounds=None,
                          mesh_sha256=hashlib.sha256(b''.join(part.tobytes() for part in (positions, corners, sizes))).hexdigest())
            if len(positions):
                matrix = np.array(evaluated.matrix_world)
                x, y, z = (positions.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]).T
                canonical = (x, z, -y)          # Blender Z-up to the repository's Y-up basis.
                result['bounds'] = dict(min=[float(axis.min()) for axis in canonical],
                                        max=[float(axis.max()) for axis in canonical])
        finally:
            evaluated.to_mesh_clear()
        result['instances'] = sum(1 for item in depsgraph.object_instances
                                  if item.is_instance and item.parent and item.parent.original == source)
        return result


def worker_main(nonce):
    import bpy
    if bpy.app.version[:2] != (4, 5):
        raise ValueError('Supported Blender version is 4.5 LTS')
    # Keep the protocol pipes private. Blender's own printing then lands in the log.
    requests, replies = os.fdopen(os.dup(0), 'rb'), os.fdopen(os.dup(1), 'wb')
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(2, 1)
    scene = BlenderScene(bpy)
    serve(requests, replies, {name: getattr(scene, name) for name in ('load_scene', 'render_frame', 'eval_geonodes')},
          dict(ready=nonce, protocol=PROTOCOL, version='.'.join(map(str, bpy.app.version))))


# --- Host half --------------------------------------------------------------------------

def resident_bytes(pid):
    """Resident memory of one process, or 0 once it is gone."""
    try:
        if sys.platform == 'darwin':
            return int(subprocess.run(['/bin/ps', '-o', 'rss=', '-p', str(pid)], capture_output=True,
                                      text=True, timeout=5, check=False).stdout.strip() or 0) * 1024
        for line in Path('/proc', str(pid), 'status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return 0


class _Worker:
    """One owned process group, its two pipes, private directory and log."""

    def __init__(self, command, memory_bytes, start_timeout):
        self.memory_bytes = memory_bytes
        self.scene = self.version = None
        self.buffer = b''
        self.tasks = 0
        self.nonce = secrets.token_hex(16)
        self.root = Path(tempfile.mkdtemp(prefix='hatch-blender-pool-'))
        self.log = self.root / 'worker.log'
        self.deadline = time.monotonic() + start_timeout
        environment = {key: os.environ[key] for key in ('PATH', 'LANG', 'LC_ALL', 'LIBGL_ALWAYS_SOFTWARE', 'EGL_PLATFORM')
                       if key in os.environ}
        environment.update(HOME=str(self.root), TMPDIR=str(self.root), BLENDER_USER_RESOURCES=str(self.root),
                           PYTHONNOUSERSITE='1')
        try:
            with self.log.open('ab') as log:
                self.process = subprocess.Popen([*command, '--', self.nonce], cwd=self.root, env=environment, bufsize=0,
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                                start_new_session=True)
        except OSError as exc:
            shutil.rmtree(self.root, ignore_errors=True)
            raise WorkerFault('BLENDER_POOL_START', 'The worker could not be started: ' + type(exc).__name__,
                              stage='blender-pool') from exc
        os.set_blocking(self.process.stdin.fileno(), False)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.checked = 0.

    def _fault(self, code, message, **details):
        return WorkerFault('BLENDER_POOL_' + code, message, stage='blender-pool', retryable=True, **details)

    def _watch(self):
        """Enforce the deadline, the memory cap and the log bound between pipe reads."""
        now = time.monotonic()
        if now > self.deadline:
            raise self._fault('TIMEOUT', 'The worker exceeded its deadline.')
        # On macOS each measurement starts a process, so take fewer of them.
        if now - self.checked >= (1 if sys.platform == 'darwin' else POLL_SECONDS):
            self.checked = now
            if self.over_memory():
                raise self._fault('MEMORY', 'The worker exceeded its resident memory cap.', expected=self.memory_bytes)
            if self.log.stat().st_size > MAX_LOG_BYTES:
                os.truncate(self.log, 0)        # Opened for appending, so writing continues at the start.

    def over_memory(self):
        return resident_bytes(self.process.pid) > self.memory_bytes

    def _line(self):
        while b'\n' not in self.buffer:
            if len(self.buffer) >= MAX_LINE_BYTES:
                raise self._fault('PROTOCOL', 'The worker sent an overlong line.')
            self._watch()
            if self.selector.select(POLL_SECONDS):
                chunk = os.read(self.process.stdout.fileno(), MAX_LINE_BYTES)
                if not chunk:
                    raise self._fault('CRASH', 'The worker exited during a task.')
                self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        return line

    def ready(self):
        """Skip Blender's banner until the hello that carries this worker's nonce."""
        skipped = 0
        while self.version is None:
            try:
                line = self._line()
            except WorkerFault as exc:
                raise WorkerFault('BLENDER_POOL_START', 'The worker did not become ready: ' + str(exc),
                                  stage='blender-pool', retryable=True) from exc
            if self.nonce.encode() in line:
                hello = self._decode(line)
                if hello.get('ready') != self.nonce or hello.get('protocol') != PROTOCOL:
                    raise self._fault('START', 'The worker speaks another protocol version.')
                self.version = str(hello.get('version'))
            skipped += len(line)
            if skipped > MAX_LINE_BYTES:
                raise self._fault('START', 'The worker printed too much before it was ready.')

    def _decode(self, line):
        try:
            value = decode_json(line)
        except RigError as exc:
            raise self._fault('PROTOCOL', 'The worker sent invalid JSON.') from exc
        if type(value) is not dict:
            raise self._fault('PROTOCOL', 'The worker sent something other than an object.')
        return value

    def call(self, command, **params):
        params = {key: value for key, value in params.items() if value is not None}
        validate_request(command, params)
        self.tasks += 1
        pending = _encode(dict(id=self.tasks, command=command, params=params))
        try:
            os.truncate(self.log, 0)            # The log then describes this task alone.
            while pending:
                try:
                    pending = pending[os.write(self.process.stdin.fileno(), pending):]
                except BlockingIOError:
                    self._watch()
                    time.sleep(.005)
            reply = self._decode(self._line())
        except OSError as exc:
            raise self._fault('CRASH', 'The worker pipe closed during a task.') from exc
        succeeded = reply.get('ok') is True
        body = reply.get('result' if succeeded else 'error')
        if reply.get('id') != self.tasks or type(body) is not dict:
            raise self._fault('PROTOCOL', 'The worker reply does not match its request.')
        if not succeeded:
            raise RigError(str(body.get('code'))[:64], str(body.get('message')), stage='blender-pool')
        return body

    def broken_while_idle(self):
        """An idle worker owes no output: readable means it exited or broke the protocol."""
        return self.version is not None and (bool(self.buffer) or bool(self.selector.select(0)))

    def tail(self):
        try:
            with self.log.open('rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4000))
                return stream.read(4000).decode('utf-8', errors='replace')
        except OSError:
            return ''

    def signal(self):
        # Signal before anything reaps the leader, while its process group ID cannot be reused.
        if self.process.returncode is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass                            # macOS answers EPERM for a group of exited processes.

    def stop(self, graceful=False):
        """End the whole process group and remove its directory. Returns the exit code."""
        try:
            if graceful and self.version is not None:
                self.deadline = time.monotonic() + SHUTDOWN_SECONDS
                self.call('shutdown')
                while not self.selector.select(POLL_SECONDS) or os.read(self.process.stdout.fileno(), MAX_LINE_BYTES):
                    self._watch()               # Leaves at end of output: the process is exiting.
                self.process.wait(timeout=max(0, self.deadline - time.monotonic()))
        except (RigError, OSError, subprocess.TimeoutExpired):
            pass
        finally:
            self.signal()
            self.process.wait()
            self.selector.close()
            self.process.stdin.close()
            self.process.stdout.close()
            shutil.rmtree(self.root, ignore_errors=True)
        return self.process.returncode


def _scene_identity(path):
    """Identify one saved scene; an edited or replaced file is a different one."""
    path = Path(path).resolve()
    _check(path.suffix.lower() == '.blend' and path.is_file(), 'SCENE', 'Choose an existing .blend file.', asset=path.name)
    info = path.stat()
    return str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _strip_png(payload):
    """Check a PNG's chunks and drop its text and time ones.

    Blender records the local .blend path, the date and render timings there, which
    would leak a path and give equal pictures different hashes.
    """
    kept, offset, kinds = [payload[:8]], 8, []
    while offset + 12 <= len(payload):
        length, kind = struct.unpack_from('>I4s', payload, offset)
        end = offset + 12 + length
        if end > len(payload) or zlib.crc32(payload[offset + 4:end - 4]) != struct.unpack_from('>I', payload, end - 4)[0]:
            break
        kinds.append(kind)
        if kind not in (b'tEXt', b'zTXt', b'iTXt', b'tIME', b'eXIf'):
            kept.append(payload[offset:end])
        offset = end
    _check(kept[0] == b'\x89PNG\r\n\x1a\n' and offset == len(payload) and kinds[:1] == [b'IHDR'] and len(kept[1]) == 25
           and kinds.count(b'IHDR') == 1 and b'IDAT' in kinds and kinds[-1:] == [b'IEND'], 'OUTPUT', 'Blender wrote no usable PNG.')
    return b''.join(kept)


def _publish_png(source, destination):
    """Copy one finished PNG beside its destination, then rename it without replacing anything."""
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as stream:
        info = os.fstat(stream.fileno())
        _check(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_PNG_BYTES, 'OUTPUT', 'Blender wrote no usable PNG.')
        payload = _strip_png(stream.read())
    descriptor, temporary = tempfile.mkstemp(prefix='.' + destination.name[:64] + '-', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _rename_no_replace(temporary, destination)
    except FileExistsError as exc:
        raise _error('OUTPUT', 'The destination exists; it was preserved.', asset=destination.name) from exc
    finally:
        Path(temporary).unlink(missing_ok=True)
    width, height = struct.unpack('>II', payload[16:24])
    return dict(path=str(destination), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                width=width, height=height)


class BlenderWorkerPool:
    """Keep ``size`` Blender processes warm. Methods block and may be called from several threads.

    ``timeout`` limits one task, scene loading included. A worker that crashes, hangs,
    breaks the protocol or passes ``memory_bytes`` is killed and replaced, and its task
    raises ``WorkerFault``; the caller decides whether to try again. ``command`` replaces
    the Blender command line, for tests.
    """

    def __init__(self, size=1, *, executable=None, timeout=300, start_timeout=60, memory_bytes=4 * 1024 ** 3,
                 threads=None, command=None):
        _check(sys.platform.startswith('linux') or sys.platform == 'darwin', 'UNSUPPORTED',
               'The worker pool needs Linux or macOS process groups and memory readings.')
        threads = max(1, (os.cpu_count() or 1) // size) if threads is None and type(size) is int and size > 0 else threads
        _check(_integer(1, MAX_WORKERS)(size) and _integer(1, 1024)(threads) and _integer(1, 2 ** 50)(memory_bytes),
               'OPTIONS', 'Worker count, threads or memory cap is out of range.')
        self.size, self.memory_bytes = size, memory_bytes
        self.timeout, self.start_timeout = self._seconds(timeout), self._seconds(start_timeout)
        if command is None:
            from rig_blender import find_blender
            command = [find_blender(executable), '--background', '--factory-startup', '--disable-autoexec',
                       '--threads', str(threads), '--python-exit-code', '1', '--python', str(Path(__file__).resolve())]
        self._command = list(command)
        self._condition = threading.Condition()
        self._closed = False
        self._owner = os.getpid()
        self._workers = set()                   # Every live process, busy or idle.
        self._slots = 0
        self._idle = []                         # Free slots, least recently used first; None needs a new process.
        self.recycled = dict(timeout=0, crash=0, memory=0, protocol=0, start=0, interrupted=0)
        atexit.register(self._abandon)
        try:
            for _ in range(size):
                self._idle.append(self._spawn())
                self._slots += 1
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _seconds(value):
        _check(type(value) in (int, float) and 0 < value <= 7 * 86400,
               'OPTIONS', 'Timeouts are positive seconds, at most one week.')
        return value

    def _spawn(self):
        worker = _Worker(self._command, self.memory_bytes, self.start_timeout)
        with self._condition:
            self._workers.add(worker)
        return worker

    def _discard(self, worker, graceful=False):
        code = worker.stop(graceful)
        with self._condition:
            self._workers.discard(worker)
        return code

    def _recycle(self, worker, reason):
        self._discard(worker)
        with self._condition:
            self.recycled[reason] += 1
            if self._closed or reason == 'start':
                return None                     # The next task tries again, so a broken install cannot spin.
        try:
            return self._spawn()
        except WorkerFault:
            return None

    def _acquire(self, scene):
        with self._condition:
            self._condition.wait_for(lambda: self._idle or self._closed)
            _check(not self._closed, 'CLOSED', 'The worker pool is closed.')
            # Prefer a worker that holds this scene, then one that holds none, then the oldest.
            index = min(range(len(self._idle)), key=lambda i: (
                0 if self._idle[i] and scene and self._idle[i].scene == scene else
                1 if self._idle[i] is None or self._idle[i].scene is None else 2, i))
            return self._idle.pop(index)

    @contextmanager
    def _lease(self, scene=None, timeout=None):
        timeout = self.timeout if timeout is None else self._seconds(timeout)
        identity = _scene_identity(scene) if scene is not None else None
        worker = self._acquire(identity)
        try:
            if worker is not None and worker.broken_while_idle():
                worker = self._recycle(worker, 'crash')
            if worker is None:
                worker = self._spawn()
            worker.ready()
            worker.deadline = time.monotonic() + timeout
            if identity is not None and worker.scene != identity:
                worker.scene = None
                worker.call('load_scene', path=identity[0])
                _check(_scene_identity(scene) == identity, 'SCENE', 'The scene file changed while it was loading.')
                worker.scene = identity
            yield worker
            if worker.over_memory():
                worker = self._recycle(worker, 'memory')
        except WorkerFault as exc:
            if worker is not None:
                exc.report['observed'] = worker.tail()
                failed, worker = worker, None
                worker = self._recycle(failed, exc.report['code'].rsplit('_', 1)[1].lower())
                exc.report['exit_code'] = failed.process.returncode
            raise
        except Exception:
            if worker is not None:
                worker.scene = None             # Reload after any failed task rather than trust what it left.
            raise
        except BaseException:
            if worker is not None:
                worker = self._recycle(worker, 'interrupted')
            raise
        finally:
            with self._condition:
                self._idle.append(worker)
                self._condition.notify_all()

    def ping(self, *, timeout=None):
        """Check one free worker and return its Blender version."""
        with self._lease(timeout=timeout) as worker:
            worker.call('ping')
            return dict(version=worker.version, pid=worker.process.pid)

    def load_scene(self, scene, *, timeout=None):
        """Load a scene into one free worker ahead of its first task."""
        with self._lease(scene, timeout) as worker:
            return dict(pid=worker.process.pid)

    def render_frame(self, scene, output, *, frame=1, width=None, height=None, samples=None, camera=None, timeout=None):
        """Render one frame of a .blend to a new PNG; omitted settings come from the scene."""
        output = Path(output).absolute()
        _check(output.suffix.lower() == '.png' and output.parent.is_dir() and not os.path.lexists(output),
               'OUTPUT', 'Choose a new .png path in an existing directory.', asset=output.name)
        settings = dict(output=str(output), frame=frame, width=width, height=height, samples=samples, camera=camera)
        validate_request('render_frame', {key: value for key, value in settings.items() if value is not None})
        with self._lease(scene, timeout) as worker:
            # Blender writes only inside the worker's directory; the checked result is copied out.
            staged = worker.root / 'frame.png'
            result = worker.call('render_frame', **{**settings, 'output': str(staged)})
            try:
                return {**result, **_publish_png(staged, output)}
            except FileNotFoundError as exc:
                raise _error('OUTPUT', 'Blender wrote no usable PNG.') from exc
            finally:
                staged.unlink(missing_ok=True)

    def eval_geonodes(self, scene, object, *, frame=1, timeout=None):
        """Evaluate one object's modifiers at a frame and measure the resulting mesh."""
        validate_request('eval_geonodes', dict(object=object, frame=frame))
        with self._lease(scene, timeout) as worker:
            return worker.call('eval_geonodes', object=object, frame=frame)

    def close(self):
        """Refuse new tasks, let running ones finish, then shut every worker down."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: len(self._idle) == self._slots)
            workers, self._idle, self._slots = [worker for worker in self._idle if worker is not None], [], 0
        for worker in workers:
            self._discard(worker, graceful=True)
        atexit.unregister(self._abandon)

    def _abandon(self):
        """Interpreter exit without close(): stop everything at once."""
        if os.getpid() != self._owner:
            return                              # A forked child does not own these processes.
        self._closed = True
        for worker in list(self._workers):
            worker.signal()
            shutil.rmtree(worker.root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


if __name__ == '__main__':
    worker_main(sys.argv[sys.argv.index('--') + 1])
