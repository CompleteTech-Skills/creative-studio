"""Keep a physics worker from outliving the command that started it.

The command can end in ways that leave it no time to stop its worker: SIGKILL,
the memory killer, a crash. On POSIX the worker therefore starts through this file.
It leaves a small watcher in the worker's own process group and then becomes the
worker, so process id and exit code stay the worker's. The watcher waits on a pipe
that only the command holds open. The system closes the pipe when the command ends,
however it ends, and the watcher then kills its own process group. A group's id
cannot be reused while the watcher is in it. A child that moves to another group
leaves this containment.

A second process holds the worker lock from outside the group. Once the watcher
dies, it waits for the group's live members to exit, even if they closed the lock
descriptor. On Windows a job object ends the worker and its children once the
worker has been assigned to it. The guard processes can remain defunct if the
system's orphan reaper doesn't collect them.

Imports are standard-library-only: the POSIX launcher runs in isolated mode.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time

if os.name == 'posix':
    import fcntl

    # Fork must see both the descriptor and its registration, or neither. The
    # host tracks slot locks, pipe writers and prepared workspace descriptors.
    # The launcher gets the worker lock via pass_fds and has its own registry
    # when it forks.
    _fork_lock = threading.Lock()
    _host_fds = set()

    def _close_forked_fds():
        for fd in _host_fds:
            os.close(fd)
        _host_fds.clear()
        _fork_lock.release()

    os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release,
                        after_in_child=_close_forked_fds)


class _Ended(BaseException):
    """A termination signal, raised where the command was so its cleanup runs."""


_termination = threading.local()


class _Termination:
    def __init__(self):
        self.received = None
        self.deferred = 0

    def handle(self, number, _frame):
        # A second signal must not interrupt the cleanup that the first one started.
        if self.received is None:
            self.received = number
            if not self.deferred:
                raise _Ended


@contextmanager
def defer_termination():
    """Delay CLI termination while a resource is being assigned a cleanup owner."""
    state = getattr(_termination, 'state', None)
    if state is None:
        yield
        return
    pending = state.received
    state.deferred += 1
    try:
        yield
    finally:
        state.deferred -= 1
        if not state.deferred and pending is None and state.received is not None:
            raise _Ended


@contextmanager
def end_on_signals():
    """Clean up on SIGTERM, SIGHUP or Ctrl+C, then end by that signal.

    For command entry points only: importing this module, or using the adapters as
    a library, changes no signal handling. An ignored signal, as under nohup, stays
    ignored. Windows has no such signals; its job object ends the worker.
    """
    watched = {}
    if os.name == 'posix':
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            previous = signal.getsignal(number)
            if previous is signal.SIG_DFL or (number == signal.SIGINT and previous is signal.default_int_handler):
                watched[number] = previous
    state = _Termination()
    previous_state = getattr(_termination, 'state', None)
    _termination.state = state
    try:
        for number in watched:
            signal.signal(number, state.handle)
        yield
    finally:
        _termination.state = previous_state
        for number, previous in watched.items():
            signal.signal(number, previous)
        if state.received is not None:
            for stream in (sys.stdout, sys.stderr):
                if stream is None:
                    continue
                try:
                    stream.flush()
                except (OSError, ValueError):
                    pass
            signal.signal(state.received, signal.SIG_DFL)
            os.kill(os.getpid(), state.received)
            # PID 1 on Linux can ignore a self-signal with the default action.
            os._exit(128 + state.received)


def _above_stdio(fd):
    if fd >= 3:
        return fd
    moved = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    os.close(fd)
    return moved


def open_host_fd(path, flags, mode=0o600, *, dir_fd=None):
    """Open a POSIX descriptor that even a fork without exec must drop."""
    with _fork_lock:
        fd = os.open(path, flags, mode, dir_fd=dir_fd)
        try:
            fd = _above_stdio(fd)
            _host_fds.add(fd)
        except BaseException:
            os.close(fd)
            raise
        return fd


def close_host_fd(fd):
    with _fork_lock:
        _host_fds.remove(fd)
        os.close(fd)


def _pipe_above_stdio():
    read, write = os.pipe()
    try:
        read = _above_stdio(read)
        write = _above_stdio(write)
    except BaseException:
        os.close(read)
        os.close(write)
        raise
    return read, write


def _launcher_pipe():
    with _fork_lock:
        read, write = _pipe_above_stdio()
        _host_fds.add(write)
        return read, write


def _open_lock(path, *, directory=None, root_info=None, create=True):
    flags = os.O_RDWR | os.O_APPEND | getattr(os, 'O_BINARY', 0)
    flags |= getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)
    if create:
        flags |= os.O_CREAT
    if directory is None:
        if path.is_symlink():
            raise OSError('Worker lock cannot be a link.')
        descriptor = os.open(path, flags, 0o600)
    else:
        descriptor = os.open(path.name, flags, 0o600, dir_fd=directory)
    try:
        if directory is None:
            named = path.lstat()
            if root_info is not None and not os.path.samestat(path.parent.lstat(), root_info):
                raise OSError('Worker slot directory changed.')
        else:
            named = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        opened = os.fstat(descriptor)
        if (not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(named.st_mode)
                or not os.path.samestat(opened, named) or opened.st_nlink != 1
                or (hasattr(os, 'getuid') and opened.st_uid != os.getuid())
                or getattr(named, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise OSError('Worker lock file is unsafe.')
        # Older versions used the umask. Secure the validated file in place.
        if os.name == 'posix' and stat.S_IMODE(opened.st_mode) != 0o600:
            os.fchmod(descriptor, 0o600)
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _take_lock(path, **options):
    with _fork_lock:
        lock = _open_lock(path, **options)
        try:
            lock = _above_stdio(lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _host_fds.add(lock)
        except BaseException:
            os.close(lock)
            raise
    return lock


@contextmanager
def command_lock(path, **options):
    """Keep the command slot through worker teardown."""
    if os.name == 'nt':
        import msvcrt
        lock = _open_lock(path, **options)
        try:
            try:
                msvcrt.locking(lock, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError from exc
            try:
                yield
            finally:
                msvcrt.locking(lock, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(lock)
        return
    lock = _take_lock(path, **options)
    try:
        yield
    finally:
        close_host_fd(lock)


def hold_worker_lock(path, **options):
    """Take the lock that the worker inherits; BlockingIOError means one still runs."""
    return _take_lock(path, **options) if os.name == 'posix' else None


def drop_worker_lock(lock, path, *, timeout=2, **options):
    """Close this command's copy, then wait until the stopped worker's copies are gone.

    A killed process lets go a moment after the signal. The lock is never unlocked
    here: if a process of the worker is really left, the next command is refused.
    """
    if lock is None:
        return
    close_host_fd(lock)
    deadline = time.monotonic() + timeout
    while True:
        try:
            probe = hold_worker_lock(path, create=False, **options)
        except FileNotFoundError:
            return  # The private slot directory was removed during the run.
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return
            time.sleep(.002)
        else:
            close_host_fd(probe)
            return


@contextmanager
def guarded_worker(command, *, lock, stop, check_launch=None, **options):
    """Run command as an owned worker; stop(process) ends it on the way out."""
    if os.name == 'posix':
        with _posix_worker(command, lock, stop, check_launch, options) as process:
            yield process
    else:
        with _windows_worker(command, stop, options) as process:
            yield process


@contextmanager
def _posix_worker(command, lock, stop, check_launch, options):
    process = None
    failure = None
    watched, alive = _launcher_pipe()
    try:
        try:
            failure, failed = _launcher_pipe()
            try:
                process = subprocess.Popen(
                    [sys.executable, '-I', '-S', os.path.abspath(__file__), str(watched), str(failed),
                     str(int('LC_CTYPE' in (options.get('env') or os.environ))), *command],
                    pass_fds=(watched, failed, lock), start_new_session=True, **options)
            finally:
                close_host_fd(failed)
        finally:
            os.close(watched)
        if check_launch is not None:
            with selectors.DefaultSelector() as ready:
                ready.register(failure, selectors.EVENT_READ)
                check_launch()
                while not ready.select(.025):
                    check_launch()
                check_launch()
        # Closed without a word once the launcher has become the worker.
        report = os.read(failure, 32)
        if report:
            number = int(report)
            raise OSError(number, os.strerror(number), command[0])
        yield process
    finally:
        try:
            if failure is not None:
                os.close(failure)
            if process is not None:
                stop(process)
        finally:
            # Also ends a worker whose Popen was interrupted before it returned.
            close_host_fd(alive)


def _group_has_live_members(group):
    """Check group membership without signaling any process by a looked-up PID."""
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    # Orphaned zombies can remain indefinitely under a non-reaping PID 1.
    # They cannot work and must not keep the slot occupied.
    try:
        if sys.platform.startswith('linux'):
            group_id = str(group).encode()
            with os.scandir('/proc') as processes:
                for process in processes:
                    if not process.name.isdecimal():
                        continue
                    try:
                        # hidepid can deny stat access for unrelated processes.
                        if os.getpgid(int(process.name)) != group:
                            continue
                        with open(os.path.join(process.path, 'stat'), 'rb') as status:
                            fields = status.read().rpartition(b')')[2].split()
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    # A zombie thread-group leader can still have live threads.
                    if fields[2] == group_id and (fields[0] not in (b'Z', b'X') or int(fields[17]) > 1):
                        return True
            return False
        listing = subprocess.run(['/bin/ps', '-A', '-o', 'pgid=', '-o', 'stat='],
                                 capture_output=True, check=True, timeout=1)
        group_id = str(group).encode()
        return any(pgid == group_id and not state.startswith(b'Z')
                   for pgid, state in (line.split() for line in listing.stdout.splitlines() if line.strip()))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        # The group exists. Retry if an inventory could not be read.
        return True


def _hold_lock_until_group_exits(group, watched, failed, finished, watching):
    os.closerange(0, 3)
    os.close(watched)
    os.close(failed)
    os.close(watching)
    # The watcher keeps this pipe open until it dies in the group teardown.
    os.read(finished, 1)
    os.close(finished)
    while _group_has_live_members(group):
        time.sleep(.025)
    os._exit(0)


def _become_worker(watched, failed, has_ctype, command):
    """Runs in the new session: leave the watcher behind, then become the worker."""
    group = os.getpgrp()
    if group != os.getpid():
        raise SystemExit('physics_worker_guard only runs as the leader of its own process group.')
    teardown = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT)
    original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, teardown)
    finished, watching = _pipe_above_stdio()
    observer = os.fork()
    if observer == 0:
        _hold_lock_until_group_exits(group, watched, failed, finished, watching)
    # Move the lock holder out of the kill group before the worker can start.
    os.setpgid(observer, observer)
    os.close(finished)
    if os.fork() == 0:
        os.closerange(0, 3)
        os.close(failed)
        for number in teardown:
            signal.signal(number, signal.SIG_IGN)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, teardown)
        while os.read(watched, 1):
            pass
        os.killpg(group, signal.SIGKILL)
    os.close(watching)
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
        signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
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
            # Children started after assignment join the job by themselves.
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
