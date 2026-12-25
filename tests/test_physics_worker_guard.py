"""A physics worker must not outlive its command; stand-in workers, no solver.

The stand-ins add to a file while they live, so no test looks up a process id.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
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
physics._run_process([sys.executable, '-I', sys.argv[2], sys.argv[3]], Path(sys.argv[3]),
                     timeout=60, memory_bytes=1024**3, output_bytes=16*1024**2)
'''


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

    def start_command(self):
        process = self.start(['-c', COMMAND, SCRIPTS, self.worker, self.work])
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

    @unittest.skipUnless(POSIX, 'Process groups and an inherited lock are the POSIX means.')
    def test_next_command_is_refused_while_a_worker_of_a_killed_command_lives(self):
        command = self.start_command()
        group = int((self.work / 'pid').read_text())
        self.assertNotEqual(group, os.getpgrp())
        # Stopped, neither worker nor watcher can end yet.
        os.killpg(group, signal.SIGSTOP)
        try:
            command.kill()
            command.wait()
            for _ in range(2):
                self.assert_busy(self.run_worker)
            self.assertFalse((self.work / 'next-stdout.log').exists())
        finally:
            os.killpg(group, signal.SIGCONT)
        self.assert_worker_ended()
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


@unittest.skipUnless(POSIX, 'The launcher and the signals are POSIX only.')
class PosixWorkerTests(WorkerGuardCase):
    def probe(self, **options):
        """The real command line; its version check runs the stand-in as Blender."""
        blender = self.root / 'blender'
        blender.write_text('#!/bin/sh\nexec "%s" -I "%s" "%s"\n' % (sys.executable, self.worker, self.work))
        blender.chmod(0o700)
        command = self.start([SCRIPTS / 'physics_backends.py', 'probe', '--blender', blender], **options)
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

    def test_command_killed_while_it_stops_its_worker_still_takes_it_along(self):
        command = self.probe()
        command.terminate()
        time.sleep(.3)  # The worker ignores SIGTERM, so stopping it takes two seconds.
        command.kill()
        self.assertEqual(command.wait(timeout=20), -signal.SIGKILL)
        self.assert_worker_ended()

    def signalled(self, body):
        code = ('import os, signal, sys; sys.path.insert(0, sys.argv[1]); import physics_worker_guard as guard\n'
                + body)
        return subprocess.run([sys.executable, '-c', code, str(SCRIPTS)], capture_output=True, text=True, timeout=20)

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
        with guard.end_on_signals():
            self.assertNotEqual(signal.getsignal(signal.SIGTERM), before[0])
        self.assertEqual([signal.getsignal(number) for number in numbers], before)

    def test_worker_interrupted_during_its_launch_ends_before_the_slot_is_free(self):
        started, popen = [], subprocess.Popen

        def interrupted(*args, **options):
            started.append(popen(*args, **options))
            self.wait_until(lambda: self.size('worker') and self.size('child'), 'The stand-in worker did not start.')
            raise KeyboardInterrupt

        with patch.object(guard.subprocess, 'Popen', interrupted), self.assertRaises(KeyboardInterrupt):
            physics._run_process([sys.executable, '-I', str(self.worker), str(self.work)], self.work,
                                 timeout=20, memory_bytes=1024**3, output_bytes=16*1024**2)
        self.assertEqual(started[0].wait(timeout=5), -signal.SIGKILL)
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


if __name__ == '__main__':
    unittest.main()
