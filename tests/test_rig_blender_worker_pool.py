"""Warm Blender worker pool: protocol, recycling and shutdown, plus opt-in real Blender renders."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import blender_worker_pool as pool_module
from blender_worker_pool import BlenderWorkerPool, MAX_LINE_BYTES, WorkerFault, serve, validate_request
from rig_errors import RigError

POSIX = sys.platform.startswith('linux') or sys.platform == 'darwin'


def alive(pid):
    """True for a running process; a zombie that only waits for its parent does not count."""
    if sys.platform.startswith('linux'):
        try:
            return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        except OSError:
            return False
    state = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith('Z')


def wait_until(condition, seconds=10):
    limit = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > limit:
            return False
        time.sleep(.02)
    return True


class PoolTestCase(unittest.TestCase):
    def assertCode(self, code, function, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], 'BLENDER_POOL_' + code, caught.exception)
        return caught.exception


class ProtocolTests(PoolTestCase):
    def talk(self, *lines, handlers=None):
        output = io.BytesIO()
        serve(io.BytesIO(b''.join(lines)), output, handlers or {}, dict(ready='n'))
        blank, hello, *replies = output.getvalue().split(b'\n')[:-1]
        self.assertEqual((blank, json.loads(hello)), (b'', dict(ready='n')))
        return [json.loads(line) for line in replies]

    @staticmethod
    def line(identifier, command, **params):
        return json.dumps(dict(id=identifier, command=command, params=params)).encode() + b'\n'

    def test_requests_are_answered_in_order_until_shutdown(self):
        seen = []
        replies = self.talk(self.line(1, 'ping'), self.line(2, 'load_scene', path='/a.blend'), self.line(3, 'shutdown'),
                            self.line(4, 'ping'), handlers=dict(load_scene=lambda path: seen.append(path) or dict(n=1)))
        self.assertEqual(replies, [dict(id=1, ok=True, result={}), dict(id=2, ok=True, result=dict(n=1)),
                                   dict(id=3, ok=True, result={})])
        self.assertEqual(seen, ['/a.blend'])

    def test_malformed_requests_get_an_error_and_the_next_one_still_runs(self):
        for bad in (b'\n', b'not json\n', b'\xff\n', b'[]\n', b'[' * 5000 + b'\n', b'{"id":1,"id":2,"command":"ping","params":{}}\n',
                    b'{"id":true,"command":"ping","params":{}}\n', b'{"id":1,"command":"ping"}\n',
                    b'{"id":1,"command":"ping","params":{},"code":"x"}\n', b'{"id":1,"command":["ping"],"params":{}}\n',
                    self.line(1, 'eval', source='1'), self.line(1, '__init__'), self.line(1, 'ping', extra=1)):
            with self.subTest(bad=bad[:60]):
                first, second = self.talk(bad, self.line(9, 'ping'))
                self.assertFalse(first['ok'])
                self.assertTrue(first['error']['code'])
                self.assertEqual(second, dict(id=9, ok=True, result={}))

    def test_a_handler_failure_is_reported_and_bounded(self):
        def fail(path):
            raise RuntimeError('\u0001' * 100000)
        first, second = self.talk(self.line(1, 'load_scene', path='/a.blend'), self.line(2, 'ping'), handlers=dict(load_scene=fail))
        self.assertEqual((first['ok'], first['error']['code'], second['ok']), (False, 'BLENDER_POOL_TASK', True))
        self.assertLessEqual(len(first['error']['message']), 2000)

    def test_an_overlong_or_cut_off_line_ends_the_worker(self):
        for bad in (b' ' * MAX_LINE_BYTES + b'\n' + self.line(1, 'ping'), self.line(1, 'ping')[:-1]):
            with self.subTest(length=len(bad)):
                self.assertCode('LIMIT', self.talk, bad)

    def test_parameters_are_checked_against_the_fixed_table(self):
        good = dict(output='/x.png', frame=1.5, width=8, height=8, samples=1, camera='Side')
        validate_request('render_frame', good)
        for change in (dict(output='x.png'), dict(output='/x.exr'), dict(output='/x\0.png'), dict(output='/\ud800.png'),
                       dict(output='/' + 'x' * 5000 + '.png'), dict(output=None), dict(frame=float('nan')), dict(frame=float('inf')),
                       dict(frame=10 ** 400), dict(frame=True), dict(frame='1'), dict(width=0), dict(width=8.0), dict(width=10 ** 6),
                       dict(samples=0), dict(camera=''), dict(camera='x' * 256), dict(python='1')):
            with self.subTest(change=str(change)[:60]):
                self.assertCode('PARAMS', validate_request, 'render_frame', {**good, **change})
        self.assertCode('PARAMS', validate_request, 'render_frame', dict(output='/x.png', frame=1, width=8))
        self.assertCode('PARAMS', validate_request, 'eval_geonodes', dict(object='A'))
        self.assertCode('PARAMS', validate_request, 'load_scene', dict(path='/etc/passwd'))
        self.assertCode('COMMAND', validate_request, 'exec', {})


@unittest.skipUnless(POSIX, 'the pool needs POSIX process groups')
class MockPoolTests(PoolTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        # Worker directories go here too, so that a leftover one is visible.
        self.private = self.folder / 'private'
        self.private.mkdir()
        patch = mock.patch.object(tempfile, 'tempdir', str(self.private))
        patch.start()
        self.addCleanup(patch.stop)

    def pool(self, size=1, mode='normal', **options):
        command = [sys.executable, str(ROOT / 'tests' / 'blender_pool_mock_worker.py'), mode]
        pool = BlenderWorkerPool(size, command=command, **{**dict(timeout=20, start_timeout=20), **options})
        self.addCleanup(pool.close)
        return pool

    def scene(self, name='a', content=b'scene'):
        path = self.folder / (name + '.blend')
        path.write_bytes(content)
        return path

    def test_one_warm_worker_serves_consecutive_frames_from_one_load(self):
        scene, pool = self.scene(), self.pool()
        results = [pool.render_frame(scene, self.folder / f'{frame}.png', frame=frame, width=6, height=5) for frame in range(1, 6)]
        self.assertEqual(len({result['pid'] for result in results}), 1)
        self.assertEqual({result['loads'] for result in results}, {1})
        self.assertEqual([(result['frame'], result['width'], result['height']) for result in results],
                         [(frame, 6, 5) for frame in range(1, 6)])
        for result in results:
            payload = Path(result['path']).read_bytes()
            self.assertEqual((hashlib.sha256(payload).hexdigest(), len(payload)), (result['sha256'], result['bytes']))
            self.assertNotIn(b'private', payload)               # Blender's metadata names local files.
        self.assertEqual(len({result['sha256'] for result in results}), 1)
        # The worker writes in its own directory, never at the destination.
        self.assertTrue(results[0]['directory'].startswith(str(self.private)))
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ['1.png', '2.png', '3.png', '4.png', '5.png', 'a.blend', 'private'])

    def test_an_edited_scene_is_loaded_again(self):
        scene, pool = self.scene(), self.pool()
        self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 1)
        self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 1)
        self.scene(content=b'another scene')
        self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 2)

    def test_a_scene_goes_back_to_the_worker_that_holds_it(self):
        first, second, pool = self.scene('a'), self.scene('b'), self.pool(2)
        owners = [pool.load_scene(first)['pid'], pool.load_scene(second)['pid']]
        self.assertNotEqual(*owners)
        for _ in range(3):
            self.assertEqual([pool.eval_geonodes(scene, 'x')['pid'] for scene in (second, first)], owners[::-1])

    def test_threads_share_the_workers(self):
        scene, pool = self.scene(), self.pool(3)
        with ThreadPoolExecutor(9) as threads:
            results = list(threads.map(lambda frame: pool.eval_geonodes(scene, 'slow', frame=frame), range(9)))
        self.assertEqual(len({result['pid'] for result in results}), 3)
        self.assertEqual({result['loads'] for result in results}, {1})

    def test_a_hung_worker_and_its_child_are_killed_and_replaced(self):
        note = self.folder / 'child.pid'
        with mock.patch.dict(os.environ, LANG=str(note)):       # LANG is one of the few variables passed on.
            pool = self.pool(timeout=2)
        scene, before = self.scene(), pool.ping()['pid']
        start = time.monotonic()
        error = self.assertCode('TIMEOUT', pool.eval_geonodes, scene, 'hang')
        self.assertLess(time.monotonic() - start, 10)
        self.assertIsInstance(error, WorkerFault)
        self.assertTrue(error.report['retryable'])
        self.assertTrue(wait_until(lambda: not alive(before) and not alive(note.read_text())))
        self.assertNotEqual(pool.eval_geonodes(scene, 'x')['pid'], before)
        self.assertEqual(pool.recycled['timeout'], 1)
        self.assertEqual(len(list(self.private.iterdir())), 1)

    def test_a_crashed_worker_is_replaced_and_its_log_is_kept_in_the_error(self):
        scene, pool = self.scene(), self.pool()
        error = self.assertCode('CRASH', pool.eval_geonodes, scene, 'crash')
        self.assertIn('native crash text', error.report['observed'])
        self.assertEqual(error.report['exit_code'], -11)
        self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 1)
        self.assertEqual(pool.recycled['crash'], 1)

    def test_a_worker_that_dies_while_idle_does_not_cost_a_task(self):
        scene, pool = self.scene(), self.pool()
        before = pool.eval_geonodes(scene, 'x')['pid']
        os.kill(before, 9)
        self.assertTrue(wait_until(lambda: not alive(before)))
        self.assertNotEqual(pool.eval_geonodes(scene, 'x')['pid'], before)

    def test_growth_past_the_memory_cap_ends_the_task(self):
        scene, pool = self.scene(), self.pool(memory_bytes=128 * 1024 ** 2)
        before = pool.ping()['pid']
        self.assertCode('MEMORY', pool.eval_geonodes, scene, 'grow')
        self.assertFalse(alive(before))
        self.assertNotEqual(pool.ping()['pid'], before)
        self.assertEqual(pool.recycled['memory'], 1)

    def test_a_worker_left_over_the_cap_is_replaced_after_its_result(self):
        scene, pool = self.scene(), self.pool(memory_bytes=128 * 1024 ** 2)
        with mock.patch.object(pool_module, 'POLL_SECONDS', 5):     # The task ends before the next reading.
            pool.ping()
            before = pool.eval_geonodes(scene, 'keep')['pid']
        self.assertEqual(pool.recycled['memory'], 1)
        self.assertNotEqual(pool.ping()['pid'], before)

    def test_broken_framing_recycles_the_worker(self):
        scene, pool = self.scene(), self.pool()
        for count, name in enumerate(('noise', 'flood', 'deep', 'wrong-id'), 1):
            with self.subTest(name=name):
                self.assertCode('PROTOCOL', pool.eval_geonodes, scene, name)
                self.assertEqual(pool.recycled['protocol'], count)
                self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 1)

    def test_an_extra_reply_is_never_taken_for_the_next_result(self):
        scene, pool = self.scene(), self.pool()
        pool.load_scene(scene)
        self.assertEqual(pool.eval_geonodes(scene, 'extra', frame=2), {})      # Request 1 loaded the scene.
        time.sleep(.2)
        self.assertEqual(pool.eval_geonodes(scene, 'x')['loads'], 1)
        self.assertEqual(pool.recycled['crash'], 1)

    def test_a_task_error_keeps_the_worker_but_reloads_the_scene(self):
        scene, pool = self.scene(), self.pool()
        before = pool.eval_geonodes(scene, 'x')
        error = self.assertCode('TASK', pool.eval_geonodes, scene, 'error')
        self.assertNotIsInstance(error, WorkerFault)
        after = pool.eval_geonodes(scene, 'x')
        self.assertEqual((after['pid'], after['loads']), (before['pid'], 2))
        self.assertCode('TASK', pool.load_scene, self.scene('b', b'broken'))
        self.assertCode('SCENE', pool.load_scene, self.scene('c', b'touch'))
        self.assertEqual(sum(pool.recycled.values()), 0)

    def test_the_log_stays_bounded_and_the_environment_is_an_allowlist(self):
        scene = self.scene()
        with mock.patch.dict(os.environ, SECRET_TOKEN='x', PYTHONPATH='x', HTTPS_PROXY='x'):
            pool = self.pool()
            result = pool.eval_geonodes(scene, 'log')
        self.assertLess(result['log'], 2 * pool_module.MAX_LOG_BYTES)
        self.assertFalse({'SECRET_TOKEN', 'PYTHONPATH', 'HTTPS_PROXY'} & set(result['environment']))

    def test_outputs_are_checked_and_never_replace_a_file(self):
        scene, pool = self.scene(), self.pool()
        taken = self.folder / 'taken.png'
        taken.write_bytes(b'mine')
        for bad in (taken, self.folder / 'x.jpg', self.folder / 'missing' / 'x.png'):
            self.assertCode('OUTPUT', pool.render_frame, scene, bad)
        for camera in ('no-file', 'not-a-png'):
            self.assertCode('OUTPUT', pool.render_frame, scene, self.folder / 'x.png', camera=camera)
        with self.assertRaises(OSError):
            pool.render_frame(scene, self.folder / 'x.png', camera='link')
        # Another writer takes the name while the frame renders.
        with mock.patch.object(pool_module.os.path, 'lexists', return_value=False):
            self.assertCode('OUTPUT', pool.render_frame, scene, taken)
        self.assertEqual(taken.read_bytes(), b'mine')
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ['a.blend', 'private', 'taken.png'])

    def test_a_damaged_png_is_refused(self):
        result = self.pool().render_frame(self.scene(), self.folder / 'x.png')
        good = Path(result['path']).read_bytes()
        self.assertEqual(pool_module._strip_png(good), good)
        damaged = [good[:cut] for cut in range(len(good))] + [good + b'x', good[:33] + good[-12:], good[:33] + good[8:]]
        damaged += [good[:at] + bytes([good[at] ^ 1]) + good[at + 1:] for at in range(len(good))]
        for payload in damaged:
            self.assertCode('OUTPUT', pool_module._strip_png, payload)

    def test_bad_input_is_refused_before_any_worker_is_used(self):
        pool = self.pool()
        for scene in (self.folder / 'gone.blend', self.folder, ROOT / 'README.md'):
            self.assertCode('SCENE', pool.load_scene, scene)
        self.assertCode('PARAMS', pool.render_frame, self.scene(), self.folder / 'x.png', frame=float('nan'))
        self.assertCode('OPTIONS', pool.ping, timeout=0)
        self.assertCode('OPTIONS', pool.ping, timeout=float('nan'))
        for options in (dict(size=0), dict(size=33), dict(size=True), dict(memory_bytes=0), dict(threads=0), dict(timeout=-1)):
            with self.subTest(options=options):
                self.assertCode('OPTIONS', self.pool, **options)
        self.assertEqual(len(list(self.private.iterdir())), 1)

    def test_a_worker_that_cannot_start_is_reported_each_time_without_a_respawn_loop(self):
        for mode, options in (('exit', {}), ('silent', dict(start_timeout=1)), ('chatty', {}), ('future', {})):
            with self.subTest(mode=mode):
                pool = self.pool(mode=mode, **options)
                error = self.assertCode('START', pool.ping)
                if mode == 'exit':
                    self.assertIn('mock refuses to start', error.report['observed'])
                self.assertEqual(list(self.private.iterdir()), [])
                self.assertCode('START', pool.ping)
        with self.assertRaises(WorkerFault):
            BlenderWorkerPool(command=[str(self.folder / 'no-such-program')])
        self.assertEqual(list(self.private.iterdir()), [])

    def test_close_waits_for_running_tasks_and_leaves_nothing(self):
        scene, pool, results = self.scene(), self.pool(2), []
        pids = [pool.load_scene(scene)['pid']]
        task = threading.Thread(target=lambda: results.append(pool.eval_geonodes(scene, 'slow')))
        task.start()
        time.sleep(.1)
        pool.close()
        task.join(10)
        self.assertEqual(results[0]['pid'], pids[0])
        self.assertFalse(alive(pids[0]))
        self.assertEqual(list(self.private.iterdir()), [])
        self.assertCode('CLOSED', pool.ping)
        pool.close()

    def test_shutdown_is_clean_first_and_forced_only_when_ignored(self):
        codes = []
        stop = pool_module._Worker.stop
        with mock.patch.object(pool_module._Worker, 'stop', lambda *args: codes.append(stop(*args)) or codes[-1]), \
                mock.patch.object(pool_module, 'SHUTDOWN_SECONDS', 3):
            for mode in ('normal', 'stubborn'):
                with self.pool(mode=mode) as pool:
                    pool.ping()
        self.assertEqual(codes, [0, -9])

    def test_a_forked_child_leaves_the_workers_alone(self):
        pool = self.pool()
        before = pool.ping()['pid']
        with mock.patch.object(pool_module.os, 'getpid', return_value=-1):
            pool._abandon()
        self.assertEqual(pool.ping()['pid'], before)

    def test_a_host_that_exits_without_close_leaves_no_worker(self):
        for ending in ('', 'import os; os._exit(0)'):
            with self.subTest(ending=ending):
                program = ('import sys; sys.path.insert(0, sys.argv[1]); from blender_worker_pool import BlenderWorkerPool\n'
                           'pool = BlenderWorkerPool(command=sys.argv[2:]); print(pool.ping()["pid"], flush=True)\n' + ending)
                result = subprocess.run([sys.executable, '-c', program, str(ROOT / 'scripts'), sys.executable,
                                         str(ROOT / 'tests' / 'blender_pool_mock_worker.py'), 'normal'],
                                        capture_output=True, text=True, timeout=30,
                                        env={**os.environ, 'TMPDIR': str(self.private)})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(wait_until(lambda: not alive(int(result.stdout))))


FIXTURES = """
import bpy, sys
from pathlib import Path
folder = Path(sys.argv[-1])
marker = 'open(%r, "w").close()' % str(folder / 'ran')


def save(name):
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + '.blend')), compress=False)


def start():
    bpy.ops.wm.read_factory_settings()
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.samples = 'CYCLES', 2
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 64, 48, 50
    return scene, bpy.data.objects['Cube']


scene, cube = start()
cube.keyframe_insert('location', frame=1)
cube.location.x = 2
cube.keyframe_insert('location', frame=5)
side = bpy.data.objects.new('Side', bpy.data.cameras.new('Side'))
side.location, side.rotation_euler = (9, 0, 0), (1.5707963, 0, 1.5707963)
scene.collection.objects.link(side)
tree = bpy.data.node_groups.new('Grid', 'GeometryNodeTree')
tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
clock, grid, out = (tree.nodes.new(name) for name in ('GeometryNodeInputSceneTime', 'GeometryNodeMeshGrid', 'NodeGroupOutput'))
grid.inputs['Vertices X'].default_value, grid.inputs['Vertices Y'].default_value = 5, 4
grid.inputs['Size Y'].default_value = 6
tree.links.new(clock.outputs['Frame'], grid.inputs['Size X'])
tree.links.new(grid.outputs['Mesh'], out.inputs[0])
plane = bpy.data.objects.new('Grid', bpy.data.meshes.new('Grid'))
plane.location, plane.hide_render = (0, 0, 1), True
scene.collection.objects.link(plane)
plane.modifiers.new('Grid', 'NODES').node_group = tree
save('scene')

scene, cube = start()
text = bpy.data.texts.new('startup.py')
text.write(marker)
text.use_module = True
curve = cube.driver_add('location', 0)
curve.driver.expression = '__import__("pathlib").Path(%r).touch() or 0' % str(folder / 'ran')
scene.use_nodes = True
node = scene.node_tree.nodes.new('CompositorNodeOutputFile')
node.base_path = str(folder / 'leak')
scene.node_tree.links.new(scene.node_tree.nodes['Render Layers'].outputs['Image'], node.inputs[0])
save('contained')

scene, cube = start()
material = bpy.data.materials.new('Script')
material.use_nodes = True
material.node_tree.nodes.new('ShaderNodeScript')
cube.data.materials.append(material)
save('script')

scene, cube = start()
scene.render.use_freestyle = True
settings = scene.view_layers[0].freestyle_settings
settings.mode = 'SCRIPT'
module = bpy.data.texts.new('style.py')
module.write(marker)
settings.modules.new().script = module
save('freestyle')

scene, cube = start()
image = bpy.data.images.new('Outside', 4, 4)
image.filepath_raw, image.file_format = str(folder / 'outside.png'), 'PNG'
image.save()
image.source = 'FILE'
image.use_fake_user = True
save('external')
"""


@unittest.skipUnless(os.environ.get('HATCH_BLENDER_POOL_TEST') == '1', 'set HATCH_BLENDER_POOL_TEST=1 and HATCH_BLENDER')
class LiveBlenderTests(PoolTestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        script = cls.folder / 'fixtures.py'
        script.write_text(FIXTURES)
        result = subprocess.run([os.environ['HATCH_BLENDER'], '--background', '--factory-startup', '--python-exit-code', '1',
                                 '--python', str(script), '--', str(cls.folder)], capture_output=True, text=True, timeout=300)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def pixels(self, path):
        from PIL import Image
        with Image.open(path) as image:
            image.load()
            return image.size, image.tobytes()

    def test_five_warm_frames_match_five_cold_ones_and_finish_sooner(self):
        scene, frames = self.folder / 'scene.blend', range(1, 6)
        start = time.monotonic()
        with BlenderWorkerPool() as pool:
            pids = {pool.ping()['pid']}
            for frame in frames:
                result = pool.render_frame(scene, self.folder / f'warm-{frame}.png', frame=frame)
                self.assertEqual((result['width'], result['height'], result['samples'], result['camera']), (32, 24, 2, 'Camera'))
            pids.add(pool.ping()['pid'])
            self.assertEqual((len(pids), sum(pool.recycled.values())), (1, 0))
        warm = time.monotonic() - start
        start = time.monotonic()
        for frame in frames:
            with BlenderWorkerPool() as pool:
                pool.render_frame(scene, self.folder / f'cold-{frame}.png', frame=frame)
        cold = time.monotonic() - start
        print(f'five frames: warm {warm:.2f}s, cold {cold:.2f}s', file=sys.stderr)
        self.assertLess(warm, cold)
        self.assertEqual(len({self.pixels(self.folder / f'warm-{frame}.png') for frame in frames}), 5)
        for frame in frames:
            self.assertEqual(*((self.folder / f'{kind}-{frame}.png').read_bytes() for kind in ('warm', 'cold')))

    def test_settings_of_one_task_do_not_reach_the_next(self):
        scene = self.folder / 'scene.blend'
        with BlenderWorkerPool() as pool:
            first = pool.render_frame(scene, self.folder / 'first.png', frame=2)
            other = pool.render_frame(scene, self.folder / 'other.png', frame=4.5, width=40, height=50, samples=3, camera='Side')
            again = pool.render_frame(scene, self.folder / 'again.png', frame=2)
            self.assertEqual((other['width'], other['height'], other['samples'], other['camera'], other['frame']),
                             (40, 50, 3, 'Side', 4.5))
            self.assertEqual(first['sha256'], again['sha256'])
            self.assertCode('CAMERA', pool.render_frame, scene, self.folder / 'x.png', camera='Cube')

    def test_geometry_nodes_are_evaluated_at_the_requested_frame(self):
        scene = self.folder / 'scene.blend'
        with BlenderWorkerPool() as pool:
            for frame in (2, 8.5, 2):
                result = pool.eval_geonodes(scene, 'Grid', frame=frame)
                self.assertEqual([result[key] for key in ('vertices', 'edges', 'polygons', 'triangles', 'instances')],
                                 [20, 31, 12, 24, 0])
                for actual, expected in zip(result['bounds']['min'] + result['bounds']['max'], (-frame / 2, 1, -3, frame / 2, 1, 3)):
                    self.assertAlmostEqual(actual, expected, places=5)
            self.assertCode('OBJECT', pool.eval_geonodes, scene, 'Cube')
            self.assertCode('OBJECT', pool.eval_geonodes, scene, 'Missing')

    def test_hostile_scenes_run_nothing_and_write_nothing(self):
        broken = self.folder / 'broken.blend'
        broken.write_bytes(b'BLENDER-v405' + b'\xff' * 4096)
        before = sorted(self.folder.iterdir())
        with BlenderWorkerPool() as pool:
            for name, code in (('script', 'SCRIPT'), ('freestyle', 'SCRIPT'), ('external', 'EXTERNAL')):
                with self.subTest(name=name):
                    self.assertCode(code, pool.render_frame, self.folder / (name + '.blend'), self.folder / 'x.png')
            self.assertCode('TASK', pool.load_scene, broken)
            contained = pool.render_frame(self.folder / 'contained.blend', self.folder / 'contained.png')
            self.assertGreater(len(set(self.pixels(contained['path'])[1])), 1)
        (self.folder / 'contained.png').unlink()
        self.assertEqual(sorted(self.folder.iterdir()), before)


if __name__ == '__main__':
    unittest.main()
