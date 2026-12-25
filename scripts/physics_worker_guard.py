"""Keep a physics worker from outliving the command that started it.

The command can end in ways that leave it no time to stop its worker: SIGKILL,
the memory killer, a crash. On POSIX the worker therefore starts through this file.
It leaves a small watcher in the worker's own process group and then becomes the
worker, so process id and exit code stay the worker's. The watcher waits on a pipe
that only the command holds open. The system closes the pipe when the command ends,
however it ends, and the watcher then kills its own process group. No process id is
stored or looked up, so an unrelated process can never be hit: a group's id cannot
be used again while the watcher is in it. A child that moves itself to another
session leaves the group and is not reached.

Worker and watcher also hold the worker lock. The system frees it when the last of
them is gone, so a lock never needs clearing, and until then it refuses a second
worker. On Windows a job object that ends with the command does the same work.

A process that the command forks without starting a program shares its open files.
While one lives, the watcher cannot tell that the command ended, but the lock holds.

Imports are standard-library-only: the POSIX launcher runs in isolated mode.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import signal
import subprocess
import sys
import time


class _Ended(BaseException):
    """A termination signal, raised where the command was so its cleanup runs."""


@contextmanager
def end_on_signals():
    """Let SIGTERM and SIGHUP clean up like Ctrl+C, then end by that signal.

    For command entry points only: importing this module, or using the adapters as
    a library, changes no signal handling. An ignored signal, as under nohup, stays
    ignored. Windows has no such signals; its job object ends the worker.
    """
    received = []

    def handle(number, _frame):
        # A second signal must not interrupt the cleanup that the first one started.
        if not received:
            received.append(number)
            raise _Ended

    watched = [getattr(signal, name) for name in ('SIGTERM', 'SIGHUP') if os.name == 'posix']
    watched = [number for number in watched if signal.getsignal(number) is signal.SIG_DFL]
    for number in watched:
        signal.signal(number, handle)
    try:
        yield
    finally:
        for number in watched:
            signal.signal(number, signal.SIG_DFL)
        if received:
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except (OSError, ValueError):
                    pass
            os.kill(os.getpid(), received[0])


def hold_worker_lock(path):
    """Take the lock that the worker inherits; BlockingIOError means one still runs."""
    if os.name != 'posix':
        return None
    import fcntl
    lock = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(lock)
        raise
    return lock


def drop_worker_lock(lock, path, *, timeout=2):
    """Close this command's copy, then wait until the stopped worker's copies are gone.

    A killed process lets go a moment after the signal. The lock is never unlocked
    here: if a process of the worker is really left, the next command is refused.
    """
    if lock is None:
        return
    os.close(lock)
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.close(hold_worker_lock(path))
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return
            time.sleep(.002)


@contextmanager
def guarded_worker(command, *, lock, stop, **options):
    """Run command as an owned worker; stop(process) ends it on the way out."""
    if os.name == 'posix':
        with _posix_worker(command, lock, stop, options) as process:
            yield process
    else:
        with _windows_worker(command, stop, options) as process:
            yield process


@contextmanager
def _posix_worker(command, lock, stop, options):
    process = None
    watched, alive = os.pipe()
    failure, failed = os.pipe()
    try:
        try:
            process = subprocess.Popen(
                [sys.executable, '-I', '-S', os.path.abspath(__file__), str(watched), str(failed),
                 str(int('LC_CTYPE' in (options.get('env') or os.environ))), *command],
                pass_fds=(watched, failed, lock), start_new_session=True, **options)
        finally:
            os.close(watched)
            os.close(failed)
        # Closed without a word once the launcher has become the worker.
        report = os.read(failure, 32)
        if report:
            number = int(report)
            raise OSError(number, os.strerror(number), command[0])
        yield process
    finally:
        os.close(failure)
        try:
            if process is not None:
                stop(process)
        finally:
            # Also ends a worker whose Popen was interrupted before it returned.
            os.close(alive)


def _become_worker(watched, failed, has_ctype, command):
    """Runs in the new session: leave the watcher behind, then become the worker."""
    if os.getpgrp() != os.getpid():
        raise SystemExit('physics_worker_guard only runs as the leader of its own process group.')
    if os.fork() == 0:
        for descriptor in (0, 1, 2, failed):
            os.close(descriptor)
        for name in ('SIGTERM', 'SIGHUP', 'SIGINT', 'SIGQUIT'):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        while os.read(watched, 1):
            pass
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os.close(watched)
    os.set_inheritable(failed, False)
    # Python ignores these for itself; the worker gets the normal behavior back.
    for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_DFL)
    if not has_ctype:
        # Python sets this for itself when no locale is given.
        os.environ.pop('LC_CTYPE', None)
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        os.write(failed, str(exc.errno).encode())
        os._exit(127)


@contextmanager
def _windows_worker(command, stop, options):
    job = _kill_on_close_job()
    try:
        process = subprocess.Popen(command, **options)
        try:
            # Children of the worker join the job by themselves.
            if not _kernel32().AssignProcessToJobObject(job, int(process._handle)) and process.poll() is None:
                raise ctypes.WinError(ctypes.get_last_error())
            yield process
        finally:
            stop(process)
    finally:
        # The command holds the only handle. The system closes it if the command
        # ends first, and closing it ends every process that is still in the job.
        _kernel32().CloseHandle(job)


def _kernel32():
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    api.CreateJobObjectW.restype = ctypes.c_void_p
    api.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    api.SetInformationJobObject.restype = ctypes.c_int
    api.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    api.AssignProcessToJobObject.restype = ctypes.c_int
    api.CloseHandle.argtypes = [ctypes.c_void_p]
    api.CloseHandle.restype = ctypes.c_int
    return api


class _BasicLimits(ctypes.Structure):
    _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                ('LimitFlags', ctypes.c_uint32), ('MinimumWorkingSetSize', ctypes.c_size_t),
                ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', ctypes.c_uint32),
                ('Affinity', ctypes.c_size_t), ('PriorityClass', ctypes.c_uint32),
                ('SchedulingClass', ctypes.c_uint32)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [('BasicLimitInformation', _BasicLimits), ('IoInfo', ctypes.c_uint64 * 6),
                ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]


def _kill_on_close_job():
    api = _kernel32()
    # No name and no inheritance: nobody else can hold this job open.
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        error = ctypes.WinError(ctypes.get_last_error())
        api.CloseHandle(job)
        raise error
    return job


if __name__ == '__main__':
    _become_worker(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
