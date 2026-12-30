"""Conservative advisory-lock recovery for prepared physics workspaces."""
from __future__ import annotations
import json, os, secrets, stat, tempfile
from pathlib import Path

_COLLECTOR = '.hatch-physics-workspace-recovery.lock'
_SUFFIX = '.hatch-lock'

def _same(a, b): return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)

def _parent(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    info = os.fstat(fd)
    owned = info.st_uid == os.getuid()
    shared_tmp = (bool(info.st_mode & stat.S_ISVTX) and bool(info.st_mode & stat.S_IWOTH))
    if not stat.S_ISDIR(info.st_mode) or not (owned or shared_tmp):
        os.close(fd); raise OSError('Workspace parent must be owned or a sticky shared temporary directory.')
    return fd

def _marker(pfd, name, create=False):
    flags = os.O_RDWR | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NONBLOCK', 0)
    if create: flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(name, flags, 0o600, dir_fd=pfd)
    try:
        named, info = os.stat(name, dir_fd=pfd, follow_symlinks=False), os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or not stat.S_ISREG(named.st_mode) or
            not _same(info, named) or info.st_nlink != 1 or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
            raise OSError('Unsafe workspace marker.')
        return fd
    except BaseException:
        os.close(fd); raise

def _remove_tree(pfd, name, expected):
    try:
        named = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        if not stat.S_ISDIR(named.st_mode) or not _same(named, expected): return False
        childfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
    except OSError: return False
    try:
        opened = os.fstat(childfd)
        if not _same(opened, expected) or opened.st_uid != os.getuid(): return False
        for child in os.listdir(childfd):
            try:
                item = os.stat(child, dir_fd=childfd, follow_symlinks=False)
                if stat.S_ISDIR(item.st_mode): _remove_tree(childfd, child, item)
                else: os.unlink(child, dir_fd=childfd)
            except OSError: continue
    finally: os.close(childfd)
    try:
        current = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        if _same(current, expected): os.rmdir(name, dir_fd=pfd); return True
    except OSError: pass
    return False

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
            try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: continue
            marker_info = os.fstat(fd)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                record = json.loads(os.read(fd, 512).decode('ascii'))
            except (ValueError, UnicodeError, OSError): continue
            expected = {'version': 1, 'uid': uid, 'workspace_dev': directory.st_dev,
                        'workspace_ino': directory.st_ino, 'marker_dev': marker_info.st_dev,
                        'marker_ino': marker_info.st_ino}
            fields = ('version', 'uid', 'workspace_dev', 'workspace_ino', 'marker_dev', 'marker_ino')
            if (type(record) is not dict or set(record) != set(fields)
                    or any(type(record[field]) is not int for field in fields)
                    or record != expected): continue
            try:
                removed = _remove_tree(pfd, name, directory)
            except OSError:
                continue
            if removed:
                try:
                    current = os.stat(marker_name, dir_fd=pfd, follow_symlinks=False)
                    if _same(current, marker_info): os.unlink(marker_name, dir_fd=pfd)
                except OSError: pass
        finally: os.close(fd)

class PreparedWorkspace:
    """Prepared directory and lock lease retained until close."""
    def __init__(self, parent, pfd, fd, name, directory, marker):
        self.path = parent / name
        self._pfd, self._fd, self._name = pfd, fd, name
        self._directory, self._marker = directory, marker
        self._closed = False
    def close(self):
        if self._closed: return
        self._closed = True
        try:
            removed = _remove_tree(self._pfd, self._name, self._directory)
            marker_name = self._name + _SUFFIX
            original_remains = False
            if not removed:
                try:
                    current = os.stat(self._name, dir_fd=self._pfd, follow_symlinks=False)
                    original_remains = stat.S_ISDIR(current.st_mode) and _same(current, self._directory)
                except OSError:
                    pass
            if not original_remains:
                try:
                    marker = os.stat(marker_name, dir_fd=self._pfd, follow_symlinks=False)
                    if _same(marker, self._marker): os.unlink(marker_name, dir_fd=self._pfd)
                except OSError: pass
        finally:
            os.close(self._fd); os.close(self._pfd)
    def __enter__(self): return self
    def __exit__(self, *_): self.close()

def _collector(pfd):
    name = _COLLECTOR + '-' + str(os.getuid())
    try: return _marker(pfd, name)
    except FileNotFoundError:
        try: return _marker(pfd, name, True)
        except FileExistsError: return _marker(pfd, name)

def reserve(parent=None, prefix='hatch-physics-prepared-'):
    """Recover eligible abandoned workspaces, then reserve a locked directory."""
    if os.name != 'posix' or not hasattr(os, 'O_NOFOLLOW'):
        raise OSError('Recovery requires POSIX no-follow operations.')
    try:
        import fcntl
    except ImportError as exc:
        raise OSError('Advisory workspace locks are unavailable.') from exc
    if not prefix or '/' in prefix or '\\' in prefix: raise ValueError('Invalid workspace prefix.')
    parent = Path(parent or tempfile.gettempdir()).absolute()
    pfd = _parent(parent); collector = fd = None; name = prefix + secrets.token_hex(12); made = False
    try:
        try:
            collector = _collector(pfd)
            fcntl.flock(collector, fcntl.LOCK_EX)
        except OSError:
            if collector is not None:
                os.close(collector)
                collector = None
        if collector is not None:
            _reclaim(pfd, prefix, fcntl)
        os.mkdir(name, 0o700, dir_fd=pfd); made = True
        directory = os.stat(name, dir_fd=pfd, follow_symlinks=False)
        marker_name = name + _SUFFIX
        fd = _marker(pfd, marker_name, True)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = os.fstat(fd)
        data = {'version': 1, 'uid': os.getuid(), 'workspace_dev': directory.st_dev,
                'workspace_ino': directory.st_ino, 'marker_dev': marker.st_dev, 'marker_ino': marker.st_ino}
        os.write(fd, json.dumps(data, sort_keys=True).encode('ascii')); os.fsync(fd); os.fsync(pfd)
        return PreparedWorkspace(parent, pfd, fd, name, directory, marker)
    except BaseException:
        if fd is not None: os.close(fd)
        if made:
            try: os.rmdir(name, dir_fd=pfd); os.unlink(name + _SUFFIX, dir_fd=pfd)
            except OSError: pass
        os.close(pfd); raise
    finally:
        if collector is not None: os.close(collector)
