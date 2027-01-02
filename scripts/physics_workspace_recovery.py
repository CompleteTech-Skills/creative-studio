"""Conservative advisory-lock recovery for prepared physics workspaces."""
from __future__ import annotations
import json, os, secrets, stat, tempfile, threading
from pathlib import Path

from physics_worker_guard import close_host_fd, open_host_fd

_SUFFIX = '.hatch-lock'
_MAX_MARKER_BYTES = 512

def _same(a, b): return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)

def _parent(path):
    fd = open_host_fd(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        owned = info.st_uid == os.getuid()
        shared_tmp = bool(info.st_mode & stat.S_ISVTX) and bool(info.st_mode & stat.S_IWOTH)
        if not stat.S_ISDIR(info.st_mode) or not (owned or shared_tmp):
            raise OSError('Workspace parent must be owned or a sticky shared temporary directory.')
        return fd
    except BaseException:
        close_host_fd(fd)
        raise

def _check_marker(pfd, name, fd):
    named = os.stat(name, dir_fd=pfd, follow_symlinks=False)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or not stat.S_ISREG(named.st_mode) or
            not _same(info, named) or info.st_nlink != 1 or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise OSError('Unsafe workspace marker.')
    return info

def _marker(pfd, name, create=False):
    flags = os.O_RDWR | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NONBLOCK', 0)
    if create: flags |= os.O_CREAT | os.O_EXCL
    fd = open_host_fd(name, flags, dir_fd=pfd)
    try:
        _check_marker(pfd, name, fd)
        return fd
    except BaseException:
        close_host_fd(fd)
        raise

def _unlink_marker(pfd, name, expected):
    try:
        current = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        if _same(current, expected): os.unlink(name, dir_fd=pfd)
    except OSError: pass

def _remove_tree(pfd, name, expected):
    try:
        named = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        if not stat.S_ISDIR(named.st_mode) or not _same(named, expected): return False
        childfd = open_host_fd(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
    except FileNotFoundError: return False
    try:
        opened = os.fstat(childfd)
        if not _same(opened, expected) or opened.st_uid != os.getuid(): return False
        for child in os.listdir(childfd):
            try:
                item = os.stat(child, dir_fd=childfd, follow_symlinks=False)
                if stat.S_ISDIR(item.st_mode): _remove_tree(childfd, child, item)
                else: os.unlink(child, dir_fd=childfd)
            except FileNotFoundError: continue
    finally: close_host_fd(childfd)
    try:
        current = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        if _same(current, expected): os.rmdir(name, dir_fd=pfd); return True
    except FileNotFoundError: pass
    return False

def _unique_fields(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError('Duplicate workspace marker field.')
        record[key] = value
    return record

def _reclaim(pfd, prefix, fcntl):
    uid = os.getuid()
    for name in os.listdir(pfd):
        if not name.startswith(prefix) or name.endswith(_SUFFIX): continue
        try:
            directory = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != uid: continue
            marker_name = name + _SUFFIX
            fd = _marker(pfd, marker_name)
        except OSError: continue
        try:
            # reserve() writes only after locking. An empty marker may still
            # be between exclusive creation and the owner's first flock.
            if os.fstat(fd).st_size == 0: continue
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker_info = os.fstat(fd)
            data = os.read(fd, _MAX_MARKER_BYTES + 1)
            if len(data) > _MAX_MARKER_BYTES or len(data) != marker_info.st_size:
                continue
            try:
                record = json.loads(data.decode('ascii'), object_pairs_hook=_unique_fields)
            except (ValueError, RecursionError):
                continue
            expected = {'version': 1, 'uid': uid, 'workspace_dev': directory.st_dev,
                        'workspace_ino': directory.st_ino, 'marker_dev': marker_info.st_dev,
                        'marker_ino': marker_info.st_ino}
            if record != expected or any(type(value) is not int for value in record.values()):
                continue
            # A lock on a detached file says nothing about the new occupant.
            current = _check_marker(pfd, marker_name, fd)
            if current.st_size != len(data) or current.st_ctime_ns != marker_info.st_ctime_ns:
                continue
            if _remove_tree(pfd, name, directory):
                _unlink_marker(pfd, marker_name, marker_info)
        except OSError:
            # Contention, unsafe markers and failed removals can all wait.
            continue
        finally:
            close_host_fd(fd)

class PreparedWorkspace:
    """Prepared directory and lock lease retained until close."""
    def __init__(self, parent, pfd, fd, name, directory, marker):
        self.path = parent / name
        self._pfd, self._fd, self._name = pfd, fd, name
        self._directory, self._marker = directory, marker
        self._pid = os.getpid()
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def active(self):
        # The child hook closed the inherited descriptors. Their numbers may
        # already have been reused by another reservation in the child.
        return not self._closed and self._pid == os.getpid()

    def close(self):
        # A forked child must never wait for a lock held in the parent.
        if self._pid != os.getpid():
            return
        with self._close_lock:
            if not self._closed:
                self._cleanup()

    def _cleanup(self):
        # Keep the lock and descriptors until cleanup succeeds, so a caller
        # can retry a failed removal without racing the next collector.
        if not _remove_tree(self._pfd, self._name, self._directory):
            try:
                current = os.stat(self._name, dir_fd=self._pfd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if _same(current, self._directory):
                    raise OSError('Prepared workspace could not be removed.')
        _unlink_marker(self._pfd, self._name + _SUFFIX, self._marker)
        self._release()

    def rollback(self):
        """Failed preparation has no caller with a handle to retry cleanup."""
        try:
            self.close()
        finally:
            if self.active:
                self._release()

    def _release(self):
        self._closed = True
        try:
            close_host_fd(self._fd)
        finally:
            close_host_fd(self._pfd)

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

def _collector(pfd):
    # Open the directory again so closing the collector releases its flock
    # independently of the descriptor retained by the workspace lease.
    return open_host_fd('.', os.O_RDONLY | os.O_DIRECTORY | getattr(os, 'O_CLOEXEC', 0), dir_fd=pfd)

def reserve(parent=None, prefix='hatch-physics-prepared-'):
    """Recover eligible abandoned workspaces, then reserve a locked directory."""
    if os.name != 'posix' or not hasattr(os, 'O_NOFOLLOW'):
        raise OSError('Recovery requires POSIX no-follow operations.')
    try:
        import fcntl
    except ImportError as exc:
        raise OSError('Advisory workspace locks are unavailable.') from exc
    if not prefix or '/' in prefix or '\\' in prefix: raise ValueError('Invalid workspace prefix.')
    parent = Path(parent or tempfile.gettempdir()).resolve()
    name = prefix + secrets.token_hex(12)
    pfd = _parent(parent)
    collector = fd = directory = None
    try:
        try:
            collector = _collector(pfd)
            fcntl.flock(collector, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if collector is not None:
                close_host_fd(collector)
                collector = None
        if collector is not None:
            _reclaim(pfd, prefix, fcntl)
        os.mkdir(name, 0o700, dir_fd=pfd)
        directory = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        marker_name = name + _SUFFIX
        fd = _marker(pfd, marker_name, True)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = _check_marker(pfd, marker_name, fd)
        data = {'version': 1, 'uid': os.getuid(), 'workspace_dev': directory.st_dev,
                'workspace_ino': directory.st_ino, 'marker_dev': marker.st_dev, 'marker_ino': marker.st_ino}
        payload = json.dumps(data, sort_keys=True).encode('ascii')
        if os.write(fd, payload) != len(payload):
            raise OSError('Incomplete workspace marker write.')
        os.fsync(fd)
        os.fsync(pfd)
        if _check_marker(pfd, marker_name, fd).st_size != len(payload):
            raise OSError('Workspace marker size changed during reservation.')
        current = os.stat(parent / name, follow_symlinks=False)
        if not stat.S_ISDIR(current.st_mode) or not _same(current, directory) or current.st_uid != os.getuid():
            raise OSError('Prepared workspace changed during reservation.')
        return PreparedWorkspace(parent, pfd, fd, name, directory, marker)
    except BaseException:
        try:
            if directory is not None:
                current = os.stat(name, dir_fd=pfd, follow_symlinks=False)
                if _same(current, directory):
                    os.rmdir(name, dir_fd=pfd)
            if fd is not None:
                _unlink_marker(pfd, marker_name, os.fstat(fd))
        except OSError: pass
        finally:
            if fd is not None: close_host_fd(fd)
            close_host_fd(pfd)
        raise
    finally:
        if collector is not None: close_host_fd(collector)
