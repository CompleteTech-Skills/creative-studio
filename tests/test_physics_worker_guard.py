"""A physics worker must not outlive its command; stand-in workers, no solver.

The stand-ins add to a file while they live, so tests can observe their activity.
"""
import io
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import physics_backends as physics
import physics_worker_guard as guard

POSIX = os.name == 'posix'
# argv: folder. Worker and child ignore SIGTERM and end by themselves after a minute.
WORKER = '''
import os, signal, subprocess, sys, time
folder, name = sys.argv[1], (sys.argv[2:] or ['worker'])[0]
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if name == 'worker':
    if sys.argv[3:] == ['wait-for-launch']:
        for _ in range(1000):
            if os.path.exists(os.path.join(folder, 'launched')):
                break
            time.sleep(.02)
        else:
            sys.exit('The launcher did not finish.')
    subprocess.Popen([sys.executable, '-I', __file__, folder, 'child'])
    with open(os.path.join(folder, 'pid.new'), 'w') as stream:
        stream.write(str(os.getpid()))
    os.replace(os.path.join(folder, 'pid.new'), os.path.join(folder, 'pid'))
for _ in range(3000):
    with open(os.path.join(folder, name), 'ab') as stream:
        stream.write(b'.')
    time.sleep(.02)
'''
COMMAND = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import physics_backends as physics
root = Path(sys.argv[3])
physics._run_process([sys.executable, '-I', sys.argv[2], sys.argv[3], 'worker', 'wait-for-launch'], root,
                     timeout=60, memory_bytes=1024**3, output_bytes=16*1024**2,
                     progress=lambda _: (root / 'launched').touch())
'''
FORKING_COMMAND = r'''
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import physics_backends as physics
root = Path(sys.argv[3])
child = None

def fork_during_run(_):
    global child
    if child is not None:
        return
    child = os.fork()
    if child == 0:
        try:
            (root / 'forked').touch()
            for _ in range(2000):
                if (root / 'release-fork').exists():
                    break
                time.sleep(.02)
        finally:
            os._exit(0)

options = dict(timeout=30, memory_bytes=1024**3, output_bytes=16*1024**2)
if sys.argv[4] == 'normal':
    worker = [sys.executable, '-I', '-c', 'from pathlib import Path; import time\n'
              'while not Path("forked").exists(): time.sleep(.02)']
else:
    worker = [sys.executable, '-I', sys.argv[2], sys.argv[3]]
try:
    physics._run_process(worker, root, progress=fork_during_run, **options)
    physics._run_process([sys.executable, '-I', '-c', 'pass'], root, label='next', **options)
    (root / 'second-run-finished').touch()
finally:
    if child:
        (root / 'release-fork').touch()
        os.waitpid(child, 0)
'''


def reset_termination_signals():
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(number, signal.SIG_DFL)


class WorkerGuardCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='hatch-guard-tests-', ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.temp = self.root / 'temp'
        self.temp.mkdir(mode=0o700)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.worker = self.root / 'worker.py'
        self.worker.write_text(WORKER, encoding='utf-8')
        # A slot of its own: other tests may run physics at the same time.
        self.environment = dict(os.environ, TMPDIR=str(self.temp), TEMP=str(self.temp), TMP=str(self.temp))
        self.environment.pop('HATCH_PHYSICS_SLOT_ROOT', None)
        for change in (patch.dict(os.environ, self.environment), patch.object(tempfile, 'tempdir', str(self.temp))):
            change.start()
            self.addCleanup(change.stop)
        os.environ.pop('HATCH_PHYSICS_SLOT_ROOT', None)

    def start(self, arguments, **options):
        process = subprocess.Popen([sys.executable, *map(str, arguments)], env=self.environment,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def start_command(self, *, close_stdio=False):
        code = 'import os; os.close(0); os.close(1)\n' + COMMAND if close_stdio else COMMAND
        process = self.start(['-c', code, SCRIPTS, self.worker, self.work])
        self.wait_until(lambda: self.size('worker') and self.size('child'), 'The stand-in worker did not start.')
        return process

    def wait_until(self, condition, message, seconds=20):
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, message)
            time.sleep(.02)

    def size(self, name):
        try:
            return (self.work / name).stat().st_size
        except FileNotFoundError:
            return 0

    def assert_lives(self, name, message=None):
        before = self.size(name)
        self.wait_until(lambda: self.size(name) != before, message or name + ' ended.', 10)

    def lives(self, name):
        before = self.size(name)
        time.sleep(.5)
        return self.size(name) != before

    def assert_worker_ended(self):
        for name in ('worker', 'child'):
            self.wait_until(lambda: not self.lives(name), 'The ' + name + ' outlived its command.', 8)

    def run_worker(self, code='pass', **options):
        return physics._run_process([sys.executable, '-I', '-c', code], self.work, label='next',
                                    **{'timeout': 20, 'memory_bytes': 1024**3, 'output_bytes': 16*1024**2, **options})

    def assert_busy(self, operation):
        with self.assertRaises(physics.BackendError) as raised:
            operation()
        self.assertEqual(raised.exception.report['code'], 'PHYSICS_BUSY')


class KilledCommandTests(WorkerGuardCase):
    def test_worker_and_child_end_with_a_killed_command_and_nothing_else_does(self):
        other = self.root / 'other'
        other.mkdir()
        # The same program, started by somebody else.
        self.start(['-I', self.worker, other, 'worker-alone'], **({'start_new_session': True} if POSIX else {}))
        command = self.start_command()
        self.assert_lives('worker')
        command.kill()
        command.wait()
        self.assert_worker_ended()
        self.work, ended = other, self.work
        self.assert_lives('worker-alone', 'A process that is not the worker was ended.')
        self.work = ended
        # The lock files of the killed command are still there and block nothing.
        self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_slot_stays_taken_until_a_timed_out_worker_is_gone(self):
        real_stop, attempts = physics._stop, []

        def stop(process):
            if not attempts:
                attempts.append(process)
                self.assertIsNone(process.poll())
                self.assert_busy(physics._slot().__enter__)
            real_stop(process)

        with patch.object(physics, '_stop', stop), self.assertRaises(physics.BackendError) as raised:
            self.run_worker('import time; time.sleep(30)', timeout=.3)
        self.assertEqual(raised.exception.report['code'], 'PHYSICS_TIMEOUT')
        self.assertEqual(len(attempts), 1)
        # A finished run lets go completely, so the next one is not refused.
        for _ in range(10):
            self.assertEqual(self.run_worker()['exit_code'], 0)


class PosixWorkerTests(WorkerGuardCase):
    def launcher_with(self, setup):
        launcher = self.root / 'test-launcher.py'
        launcher.write_text('import os, runpy, signal, sys, time\nfrom pathlib import Path\n'
                            + f'launch = runpy.run_path({guard.__file__!r})["_become_worker"]\n'
                            + setup
                            + '\nlaunch(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])\n')
        return launcher

    def test_next_command_is_refused_while_a_worker_of_a_killed_command_lives(self):
        for close_stdio in (False, True):
            with self.subTest(close_stdio=close_stdio):
                for name in ('worker', 'child', 'launched', 'next-stdout.log'):
                    (self.work / name).unlink(missing_ok=True)
                command = self.start_command(close_stdio=close_stdio)
                group = int((self.work / 'pid').read_text())
                self.assertNotEqual(group, os.getpgrp())
                # Stopped, neither worker nor watcher can end yet.
                os.killpg(group, signal.SIGSTOP)
                try:
                    command.kill()
                    self.assertEqual(command.wait(timeout=20), -signal.SIGKILL)
                    for _ in range(2):
                        self.assert_busy(self.run_worker)
                    self.assertFalse((self.work / 'next-stdout.log').exists())
                finally:
                    os.killpg(group, signal.SIGCONT)
                self.assert_worker_ended()
                self.assertEqual(self.run_worker()['exit_code'], 0)

    def probe(self, **options):
        """The real command line; its version check runs the stand-in as Blender."""
        blender = self.root / 'blender'
        blender.write_text('#!/bin/sh\nexec "%s" -I "%s" "%s"\n' % (sys.executable, self.worker, self.work))
        blender.chmod(0o700)
        command = self.start([SCRIPTS / 'physics_backends.py', 'probe', '--blender', blender],
                             preexec_fn=reset_termination_signals, **options)
        self.wait_until(lambda: self.size('worker') and self.size('child'), 'The stand-in worker did not start.')
        return command

    def workspaces(self):
        return [path.name for path in self.temp.iterdir() if not path.name.startswith('hatch-physics-workers-')]

    def test_termination_signals_clean_up_and_stay_visible_in_the_exit_code(self):
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            with self.subTest(signal=number.name):
                for name in ('worker', 'child'):
                    (self.work / name).unlink(missing_ok=True)
                command = self.probe()
                self.assertEqual(len(self.workspaces()), 1)
                command.send_signal(number)
                self.assertEqual(command.wait(timeout=20), -number)
                self.assertEqual(self.workspaces(), [])
                self.assertFalse(self.lives('worker') or self.lives('child'))
                self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_demo_cleans_up_when_terminated_during_workspace_lifecycle(self):
        code = '''
import os, signal, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
# The 2D delivery environment has no native geometry dependencies.
sys.modules['numpy'] = None
import physics_backends as physics
import physics_worker_guard as guard

destination, phase, signame = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
mkdir, mkdtemp, resolve = os.mkdir, tempfile.mkdtemp, Path.resolve
def terminate():
    (destination.parent / 'signal-sent').touch()
    os.kill(os.getpid(), getattr(signal, signame))

def make_stage(name, *args, **kwargs):
    mkdir(name, *args, **kwargs)
    if phase in ('stage created', 'export stage created') and str(name).startswith(stage_prefix):
        # Interrupt before private_stage_fd has even opened the directory.
        mkdir(name + '/marker', dir_fd=kwargs['dir_fd'])
        terminate()

stage_prefix = '.physics-export-' if phase == 'export stage created' else '.physics-demo-'
# Keep descriptor support detection working with the instrumented mkdir.
os.supports_dir_fd = os.supports_dir_fd | {make_stage}
os.mkdir = make_stage

def make_directory(*args, **kwargs):
    path = mkdtemp(*args, **kwargs)
    if phase == 'workspace created' and Path(path).name.startswith('hatch-physics-prepared-'):
        terminate()
    return path

def resolve_directory(path, *args, **kwargs):
    if phase == 'workspace resolved' and path.name.startswith('hatch-physics-prepared-'):
        terminate()
    return resolve(path, *args, **kwargs)

def on_return(frame, event, value):
    if (event == 'return' and frame.f_code.co_name in ('prepare', '_prepare')
            and isinstance(value, physics.PreparedSimulation)):
        sys.setprofile(None)
        terminate()

def admit_fixture(root, world, project_manifest):
    from scene3d_contracts import load_project
    bundle = load_project(root, project_manifest)
    # Handoff precedes simulation, so no decoded meshes are needed.
    resources = [doc['resources'] for doc in bundle['documents'].values() if doc['kind'] == 'scene3d-asset']
    return bundle, {}, sum(r['vertices'] for r in resources), sum(r['triangles'] for r in resources)

physics._source_admission = admit_fixture
tempfile.mkdtemp = make_directory
Path.resolve = resolve_directory
physics.BlenderBackend._discover = lambda self: {}
sys.argv = [physics.__file__, 'demo', str(destination)]
with guard.end_on_signals():
    if phase == 'workspace handed off':
        sys.setprofile(on_return)
    if phase in ('stage populated', 'stage cleanup'):
        import atomic_publish
        from physics_publication import publish_checked_directory, write_inventory

        def build(scratch):
            write_inventory(scratch, {'sources/input': b'source', 'cache/state': b'output'})
            if phase == 'stage populated':
                terminate()
                (destination.parent / 'continued').touch()
            return {'file': b'data'}

        clear = atomic_publish._clear_private_directory_fd
        def clear_stage(fd):
            if phase == 'stage cleanup' and 'sources' in os.listdir(fd):
                terminate()
            clear(fd)

        atomic_publish._clear_private_directory_fd = clear_stage
        publish_checked_directory(destination, build, workspace=True)
    elif phase == 'export stage created':
        from physics_publication import publish_checked_directory
        publish_checked_directory(destination, lambda: {'file': b'data'})
    else:
        physics.main()
'''
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            for phase in ('stage created', 'workspace created', 'workspace resolved',
                          'workspace handed off', 'stage populated', 'stage cleanup', 'export stage created'):
                with self.subTest(signal=number.name, phase=phase):
                    case = self.work / f'{number.name}-{phase}'
                    case.mkdir()
                    command = self.start(['-c', code, SCRIPTS, case / 'demo', phase, number.name],
                                         preexec_fn=reset_termination_signals)
                    self.assertEqual(command.wait(timeout=20), -number)
                    self.assertTrue((case / 'signal-sent').exists())
                    self.assertFalse((case / 'continued').exists())
                    self.assertEqual(self.workspaces(), [])
                    # Only the empty outer wrapper is retained by descriptor publication.
                    stages = list(case.glob('.physics-*-*'))
                    self.assertEqual(len(stages), 1)
                    prefix = '.physics-export-' if phase == 'export stage created' else '.physics-demo-'
                    self.assertTrue(stages[0].name.startswith(prefix))
                    self.assertEqual(list(stages[0].iterdir()), [])
                    self.assertFalse((case / 'demo').exists())

    def test_command_killed_while_it_stops_its_worker_still_takes_it_along(self):
        command = self.probe()
        command.terminate()
        time.sleep(.3)  # The worker ignores SIGTERM, so stopping it takes two seconds.
        command.kill()
        self.assertEqual(command.wait(timeout=20), -signal.SIGKILL)
        self.assert_worker_ended()

    def test_watcher_survives_term_before_installing_its_signal_handlers(self):
        launcher = self.launcher_with('''
set_handler = signal.signal
def pause_before_installing(number, handler):
    if number == signal.SIGTERM and handler == signal.SIG_IGN:
        Path('watcher-paused').touch()
        for _ in range(1000):
            if Path('resume-watcher').exists():
                break
            time.sleep(.02)
    return set_handler(number, handler)
signal.signal = pause_before_installing
''')
        setup = '''
import os, signal
import physics_worker_guard as guard
guard.__file__ = sys.argv[4]
kill_group = os.killpg
def report_term(group, number):
    kill_group(group, number)
    if number == signal.SIGTERM:
        (root / 'group-signalled').touch()
os.killpg = report_term
with guard.end_on_signals():
'''
        before, run = COMMAND.split('physics._run_process', 1)
        code = before + setup + '    physics._run_process' + run
        command = self.start(['-c', code, SCRIPTS, self.worker, self.work, launcher],
                             preexec_fn=reset_termination_signals)
        try:
            self.wait_until(lambda: (self.work / 'watcher-paused').exists() and self.size('child'),
                            'The worker did not start while the watcher was paused.')
            command.terminate()
            self.wait_until(lambda: (self.work / 'group-signalled').exists(),
                            'The command did not signal the worker group.', seconds=1.5)
            command.kill()
            self.assertEqual(command.wait(timeout=30), -signal.SIGKILL)
        finally:
            (self.work / 'resume-watcher').touch()
        try:
            self.assert_worker_ended()
        finally:
            if self.lives('worker'):
                os.killpg(int((self.work / 'pid').read_text()), signal.SIGKILL)

    def test_lockless_group_helper_keeps_the_slot_after_the_lock_holders_exit(self):
        launcher = self.launcher_with('''
kill_group = os.killpg
def kill_while_helper_is_stuck(group, number):
    if number != signal.SIGKILL:
        return kill_group(group, number)
    # Model a helper that cannot exit on SIGKILL yet. Kill the worker
    # and end the watcher now, leaving the close-fds helper in the group.
    os.kill(group, number)
    Path('watcher-exiting').touch()
    os._exit(0)
os.killpg = kill_while_helper_is_stuck
''')
        self.worker.write_text('''
import subprocess, sys, time
if sys.argv[2] == 'worker':
    subprocess.Popen([sys.executable, '-I', __file__, sys.argv[1], 'child'], close_fds=True)
    time.sleep(30)
else:
    from pathlib import Path
    for _ in range(1500):
        if Path('release-helper').exists():
            break
        with open('child', 'ab') as stream:
            stream.write(b'.')
        time.sleep(.02)
''')
        code = 'import sys; sys.path.insert(0, sys.argv[1]); import physics_worker_guard as guard\n' \
               'guard.__file__ = sys.argv[4]\n' + COMMAND
        command = self.start(['-c', code, SCRIPTS, self.worker, self.work, launcher])
        try:
            self.assert_lives('child')
            command.kill()
            self.assertEqual(command.wait(timeout=30), -signal.SIGKILL)
            self.wait_until(lambda: (self.work / 'watcher-exiting').exists(), 'The watcher did not end.')
            # Retry after both original lock holders have had time to exit.
            for _ in range(10):
                self.assert_busy(self.run_worker)
                time.sleep(.025)
            self.assert_lives('child')
        finally:
            (self.work / 'release-helper').touch()
        self.wait_until(lambda: not self.lives('child'), 'The helper did not exit after release.')
        self.assertEqual(self.run_worker()['exit_code'], 0)

    def signalled(self, body):
        code = ('import os, signal, sys; sys.path.insert(0, sys.argv[1]); import physics_worker_guard as guard\n'
                + body)
        return subprocess.run([sys.executable, '-c', code, str(SCRIPTS)], capture_output=True,
                              text=True, timeout=20, preexec_fn=reset_termination_signals)

    def test_exit_status_when_the_kernel_ignores_the_default_self_signal(self):
        for number in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=number.name):
                result = self.signalled(f'''
number = signal.{number.name}

def ignored(pid, signum):
    assert pid == os.getpid() and signum == number
    assert signal.getsignal(signum) == signal.SIG_DFL

with guard.end_on_signals():
    try:
        os.kill(os.getpid(), number)
    finally:
        print('cleaned')
        os.kill = ignored
''')
                self.assertEqual((result.returncode, result.stdout, result.stderr),
                                 (128 + number, 'cleaned\n', ''))

    def test_second_signal_does_not_interrupt_the_cleanup(self):
        result = self.signalled('''
with guard.end_on_signals():
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        print('went on')
    finally:
        os.kill(os.getpid(), signal.SIGHUP)
        print('cleaned')
''')
        self.assertEqual((result.returncode, result.stdout), (-signal.SIGTERM, 'cleaned\n'), result.stderr)

    def test_ignored_hangup_stays_ignored(self):
        result = self.signalled('''
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with guard.end_on_signals():
    os.kill(os.getpid(), signal.SIGHUP)
os.kill(os.getpid(), signal.SIGHUP)
print('finished')
''')
        self.assertEqual((result.returncode, result.stdout), (0, 'finished\n'), result.stderr)

    def test_library_use_changes_no_signal_handler(self):
        numbers = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
        before = [signal.getsignal(number) for number in numbers]
        self.run_worker()
        self.assertEqual([signal.getsignal(number) for number in numbers], before)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        try:
            with guard.end_on_signals():
                self.assertIsNot(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        finally:
            signal.signal(signal.SIGTERM, before[0])
        self.assertEqual([signal.getsignal(number) for number in numbers], before)

    def start_forking_command(self, mode):
        command = self.start(['-c', FORKING_COMMAND, SCRIPTS, self.worker, self.work, mode])
        self.addCleanup((self.work / 'release-fork').touch)
        self.wait_until(lambda: (self.work / 'forked').exists(), 'The host did not fork during the run.')
        return command

    def test_forked_host_child_cannot_keep_the_slot_after_a_normal_run(self):
        command = self.start_forking_command('normal')
        self.assertEqual(command.wait(timeout=20), 0)
        self.assertTrue((self.work / 'second-run-finished').exists())

    def test_forked_host_child_cannot_keep_the_worker_after_a_hard_kill(self):
        command = self.start_forking_command('kill')
        self.wait_until(lambda: self.size('worker') and self.size('child'), 'The stand-in worker did not start.')
        command.kill()
        self.assertEqual(command.wait(timeout=20), -signal.SIGKILL)
        self.assert_worker_ended()
        self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_removing_the_slot_directory_does_not_fail_a_finished_worker(self):
        def remove_slot(_):
            if not (self.work / 'slot-removed').exists():
                for slot in self.temp.glob('hatch-physics-workers-*'):
                    shutil.rmtree(slot)
                (self.work / 'slot-removed').touch()

        result = self.run_worker('from pathlib import Path; import time\n'
                                 'while not Path("slot-removed").exists(): time.sleep(.02)',
                                 progress=remove_slot)
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_dropping_the_host_lock_does_not_unlock_a_worker_copy(self):
        path = self.root / 'worker.lock'
        lock = guard.hold_worker_lock(path)
        try:
            holder = self.start(['-c', 'import time; time.sleep(30)'], pass_fds=(lock,))
        finally:
            guard.drop_worker_lock(lock, path, timeout=0)
        with self.assertRaises(BlockingIOError):
            guard.hold_worker_lock(path)
        holder.kill()
        holder.wait(timeout=20)
        guard.drop_worker_lock(guard.hold_worker_lock(path), path)

    def test_explicit_slot_checks_the_worker_lock_before_launch(self):
        slot = self.root / 'explicit'
        slot.mkdir(mode=0o700)
        lock = slot / 'worker.lock'
        with patch.dict(os.environ, HATCH_PHYSICS_SLOT_ROOT=str(self.root / 'other')):
            holder = guard.hold_worker_lock(lock)
            try:
                self.assert_busy(lambda: self.run_worker(slot_root=slot))
                self.assertEqual(self.run_worker()['exit_code'], 0)
            finally:
                guard.drop_worker_lock(holder, lock)
            target = self.root / 'target'
            os.link(lock, target)
            with self.assertRaises(physics.BackendError) as raised:
                self.run_worker(slot_root=slot)
            self.assertEqual(raised.exception.report['code'], 'PHYSICS_LOCK')
            lock.unlink()
            self.assertEqual(self.run_worker(slot_root=slot)['exit_code'], 0)

    def test_worker_lock_rejects_a_symlink(self):
        lock = self.root / 'worker.lock'
        target = self.root / 'target'
        target.write_text('keep')
        lock.symlink_to(target)
        with self.assertRaises(OSError):
            guard.hold_worker_lock(lock)
        self.assertEqual(target.read_text(), 'keep')

    def test_waiting_for_the_launcher_can_time_out_or_be_cancelled(self):
        launcher = self.root / 'slow-launcher.py'
        launcher.write_text('import signal\nsignal.signal(signal.SIGTERM, signal.SIG_DFL)\n'
                            'from pathlib import Path\nimport time\n'
                            'Path("launching").touch()\ntime.sleep(3)\nPath("launched").touch()\n')
        launching = self.work / 'launching'

        class CancelDuringLaunch:
            def is_set(self):
                return launching.exists()

        for expected, options in (('PHYSICS_TIMEOUT', {'timeout': .2}),
                                  ('PHYSICS_CANCELLED', {'cancel_token': CancelDuringLaunch()})):
            with self.subTest(expected=expected), patch.object(guard, '__file__', str(launcher)):
                launching.unlink(missing_ok=True)
                with self.assertRaises(physics.BackendError) as raised:
                    self.run_worker(**options)
                self.assertEqual(raised.exception.report['code'], expected)
                self.assertFalse((self.work / 'launched').exists())
        self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_launch_and_worker_share_one_deadline(self):
        launcher = self.launcher_with('signal.signal(signal.SIGTERM, signal.SIG_DFL)\ntime.sleep(2)\n')
        code = ('from pathlib import Path\nimport time\n'
                'Path("started").touch()\ntime.sleep(3)\nPath("finished").touch()')
        with patch.object(guard, '__file__', str(launcher)), self.assertRaises(physics.BackendError) as raised:
            self.run_worker(code, timeout=4)
        self.assertEqual(raised.exception.report['code'], 'PHYSICS_TIMEOUT')
        self.assertTrue((self.work / 'started').exists())
        self.assertFalse((self.work / 'finished').exists())

    def test_discovery_respects_the_remaining_operation_budget(self):
        launcher = self.launcher_with('signal.signal(signal.SIGTERM, signal.SIG_DFL)\ntime.sleep(2)\n')
        for backend in (physics.BlenderBackend(sys.executable), physics.PyBulletBackend(sys.executable)):
            with self.subTest(backend=backend.backend_id), patch.object(guard, '__file__', str(launcher)):
                with self.assertRaises(physics.BackendError) as raised:
                    backend._discover(deadline=time.monotonic() + .5)
                self.assertEqual(raised.exception.report['code'], 'PHYSICS_TIMEOUT')

    def test_fork_during_launch_does_not_keep_the_status_pipe_open(self):
        popen = subprocess.Popen
        children = []
        release = self.work / 'release-launch-fork'
        forked = self.work / 'launch-forked'

        def fork_before_launcher(*args, **options):
            if not children:
                child = os.fork()
                if child == 0:
                    try:
                        forked.touch()
                        for _ in range(1000):
                            if release.exists():
                                break
                            time.sleep(.02)
                    finally:
                        os._exit(0)
                children.append(child)
                self.wait_until(forked.exists, 'The forked host child did not start.')
            return popen(*args, **options)

        try:
            with patch.object(guard.subprocess, 'Popen', fork_before_launcher):
                self.assertEqual(self.run_worker(timeout=2)['exit_code'], 0)
            self.assertEqual(os.waitpid(children[0], os.WNOHANG), (0, 0))
        finally:
            release.touch()
            for child in children:
                os.waitpid(child, 0)

    def test_worker_interrupted_during_its_launch_ends_before_the_slot_is_free(self):
        started, popen = [], subprocess.Popen

        def interrupted(*args, **options):
            started.append(popen(*args, **options))
            self.wait_until(lambda: self.size('worker') and self.size('child'), 'The stand-in worker did not start.')
            raise KeyboardInterrupt

        with patch.object(guard.subprocess, 'Popen', interrupted), self.assertRaises(KeyboardInterrupt):
            physics._run_process([sys.executable, '-I', str(self.worker), str(self.work)], self.work,
                                 timeout=20, memory_bytes=1024**3, output_bytes=16*1024**2)
        self.assertEqual(started[0].wait(timeout=30), -signal.SIGKILL)
        self.assertFalse(self.lives('worker') or self.lives('child'))
        with physics._slot():
            pass

    def test_worker_keeps_its_own_environment_signals_and_exit_code(self):
        def run(label, *command):
            try:
                return physics._run_process(list(command), self.work, timeout=20, memory_bytes=1024**3,
                                            output_bytes=16*1024**2, label=label)['exit_code']
            except physics.BackendError as exc:
                return exc.report['process_exit_code']

        for variables in ({}, {'LANG': 'C'}):
            with patch.dict(os.environ, variables, clear=not variables):
                self.assertEqual(run('env', '/usr/bin/env'), 0)
                seen = dict(line.split('=', 1) for line in (self.work / 'env-stdout.log').read_text().splitlines())
                seen.pop('__CF_USER_TEXT_ENCODING', None)  # macOS adds it to every process.
                self.assertEqual(seen, physics._environment(self.work))
        self.assertEqual(run('pipe', '/bin/sh', '-c', 'kill -PIPE $$'), -signal.SIGPIPE)
        self.assertEqual(run('exit', '/bin/sh', '-c', 'exit 7'), 7)
        original_mask = signal.pthread_sigmask(signal.SIG_SETMASK, {signal.SIGHUP, signal.SIGUSR1})
        try:
            code = 'import signal; assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == {signal.SIGHUP, signal.SIGUSR1}'
            self.assertEqual(run('mask', sys.executable, '-I', '-c', code), 0)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
        # The process id is the worker's: the memory and exit checks watch the worker.
        with physics._slot() as lock, guard.guarded_worker(
                ['/bin/sh', '-c', 'echo $$'], lock=lock, stop=physics._stop, stdout=subprocess.PIPE) as process:
            with process.stdout:
                self.assertEqual(int(process.stdout.read()), process.pid)

    def test_backend_that_cannot_start_reports_its_error_and_frees_the_slot(self):
        plain = self.root / 'not-executable'
        plain.write_text('')
        for path, reason in ((plain, 'Permission denied'), (self.root / 'missing', 'No such file')):
            with self.assertRaises(physics.BackendError) as raised:
                physics._run_process([str(path)], self.work, timeout=20, memory_bytes=1024**3, output_bytes=1024**2)
            self.assertEqual(raised.exception.report['code'], 'PHYSICS_BACKEND_CRASH')
            self.assertIn(reason, str(raised.exception))
            self.assertIn(str(path), str(raised.exception))
            self.assertEqual(self.run_worker()['exit_code'], 0)

    def test_launcher_refuses_a_process_group_it_does_not_lead(self):
        # Otherwise its watcher would end the group of whoever started it.
        marker = self.root / 'ran'
        result = subprocess.run([sys.executable, '-I', '-S', guard.__file__, '0', '1', '1', '/usr/bin/touch', str(marker)],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 1)
        self.assertIn('process group', result.stderr)
        self.assertFalse(marker.exists())


class LinuxWorkerTests(unittest.TestCase):
    def test_zombie_group_ignores_unreadable_stat_outside_its_group(self):
        group, unrelated, member = 100, 1, 101
        processes = [SimpleNamespace(name=str(pid), path=f'/proc/{pid}') for pid in (unrelated, member)]

        for state, threads, live in ((b'Z', 1, False), (b'Z', 2, True), (b'S', 1, True)):
            with self.subTest(state=state, threads=threads):
                def read_stat(path, _mode):
                    if path != f'/proc/{member}/stat':
                        raise PermissionError(path)
                    fields = [state, b'1', str(group).encode(), *([b'0'] * 14), str(threads).encode()]
                    return io.BytesIO(b'101 (worker ) name) ' + b' '.join(fields))

                with patch.object(guard.os, 'killpg'), patch.object(guard.os, 'scandir') as scan, \
                        patch.object(guard.os, 'getpgid', side_effect={unrelated: unrelated, member: group}.__getitem__), \
                        patch('builtins.open', side_effect=read_stat) as read:
                    scan.return_value.__enter__.return_value = iter(processes)
                    self.assertEqual(guard._group_has_live_members(group), live)
                    read.assert_called_once_with(f'/proc/{member}/stat', 'rb')


# Delivery treats an unexpected skip as a failure. Discover only applicable tests.
if not POSIX:
    del PosixWorkerTests
if not sys.platform.startswith('linux'):
    del LinuxWorkerTests


if __name__ == '__main__':
    unittest.main()
