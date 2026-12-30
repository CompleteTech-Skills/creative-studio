"""Standard-library-only filesystem publication shared by archive workflows."""
import ctypes
import errno
import os
import sys
import stat


_UNAVAILABLE_MESSAGE = 'Atomic exclusive rename is unavailable on this system.'
_DRIVE_LIMIT = "This drive can't publish without the risk of replacing something"
_UNSUPPORTED_MESSAGE = f'{_DRIVE_LIMIT}; choose a folder on another drive.'
_AMBIGUOUS_MESSAGE = (f'{_DRIVE_LIMIT}; choose a folder on another drive only '
                      'if your system supports exclusive rename.')
_ENOSYS_MESSAGE = (f'{_DRIVE_LIMIT} because exclusive rename is unavailable on this system. '
                   'Use a system that supports it and, if needed, choose a folder on another drive.')
_DIAGNOSTIC_MESSAGES = frozenset((
    _UNAVAILABLE_MESSAGE,
    _UNSUPPORTED_MESSAGE,
    _AMBIGUOUS_MESSAGE,
    _ENOSYS_MESSAGE,
))


def _publication_diagnostic(error):
    """Return atomic_publish's static path-free diagnostic for an OSError, or None."""
    if not isinstance(error, OSError) or error.errno != errno.ENOTSUP:
        return None
    message = error.strerror
    return message if type(message) is str and message in _DIAGNOSTIC_MESSAGES else None


def _windows_rename_error(error, destination):
    code = getattr(error, 'winerror', None)
    if code == 50:  # ERROR_NOT_SUPPORTED
        return OSError(errno.ENOTSUP, _UNSUPPORTED_MESSAGE, str(destination))
    if code == 120:  # ERROR_CALL_NOT_IMPLEMENTED
        return OSError(errno.ENOTSUP, _UNAVAILABLE_MESSAGE, str(destination))
    return error


def _destination_inside_source(stage, destination, source_dir_fd, destination_dir_fd):
    """Check actual parent ancestry, including aliases and pinned directories.

    If ancestry cannot be inspected, preserve EINVAL rather than misdiagnose it.
    """
    try:
        source = os.stat(stage, dir_fd=source_dir_fd, follow_symlinks=False)
        if not stat.S_ISDIR(source.st_mode):
            return False
        directory = '.'
        if destination_dir_fd is None:
            # A directory target may end in slashes even when it doesn't exist.
            # Strip only those slashes, keeping aliases and '..' for the kernel.
            target = os.fsdecode(destination)
            directory = os.path.dirname(target.rstrip('/') or target) or '.'
        search = getattr(os, 'O_PATH', getattr(os, 'O_SEARCH', None))
        if search is None:
            # stat needs only search permission. Keep '..' components so the
            # kernel follows actual ancestry even through directory aliases.
            current = os.stat(directory, dir_fd=destination_dir_fd)
            while not os.path.samestat(current, source):
                directory = os.path.join(directory, '..')
                above = os.stat(directory, dir_fd=destination_dir_fd)
                if os.path.samestat(current, above):
                    return False
                current = above
            return True
        flags = search | os.O_DIRECTORY
        parent = (os.dup(destination_dir_fd) if destination_dir_fd is not None
                  else os.open(directory, flags))
        try:
            current = os.fstat(parent)
            while not os.path.samestat(current, source):
                # Transfer ownership before close or fstat can fail or be interrupted.
                previous, parent = parent, os.open('..', flags, dir_fd=parent)
                os.close(previous)
                above = os.fstat(parent)
                if os.path.samestat(current, above):
                    return False
                current = above
            return True
        finally:
            os.close(parent)
    except OSError:
        return True


def _validate_publication_path(path):
    """Reject null bytes in the exact encoded path used for publication."""
    encoded = os.fsencode(path)
    if b'\0' in encoded:
        raise ValueError('publication path must not contain a null byte')
    return encoded


def _rename_no_replace(stage, destination, *, source_dir_fd=None, destination_dir_fd=None):
    """Publish atomically without replacing even a racing empty directory.

    Windows os.rename has exclusive semantics. POSIX os.rename does not, so
    use the operating system's exclusive rename and fail closed if unsupported.
    Linux: man7.org/linux/man-pages/man2/rename.2.html (RENAME_NOREPLACE).
    macOS: Apple's sys/stdio.h and renamex_np(2) (RENAME_EXCL).
    Optional directory descriptors pin both parents across path replacement;
    this mode accepts basenames only and fails closed where unsupported.
    A null byte in either path is refused on every platform: the system call
    reads a C string, so it would silently use the shortened name instead.
    """
    stage, destination = os.fspath(stage), os.fspath(destination)
    relative = source_dir_fd is not None or destination_dir_fd is not None
    if relative:
        if source_dir_fd is None or destination_dir_fd is None:
            raise ValueError('both source and destination directory descriptors are required')
        for descriptor in (source_dir_fd, destination_dir_fd):
            if type(descriptor) is not int or descriptor < 0 or not stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise ValueError('publication descriptor must identify an open directory')
        for name in (stage, destination):
            raw = name
            if not isinstance(raw, str) or raw in ('', '.', '..') or '/' in raw or '\\' in raw or '\0' in raw:
                raise ValueError('descriptor-relative publication requires a single filename')
    old, new = _validate_publication_path(stage), _validate_publication_path(destination)
    if os.name == 'nt':
        if relative:
            raise OSError(errno.ENOTSUP, 'descriptor-relative publication is unavailable on Windows')
        try:
            os.rename(stage, destination)
        except OSError as error:
            raise _windows_rename_error(error, destination)
        return
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith('linux') and hasattr(library, 'renameat2'):
        operation = library.renameat2
        operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        operation.restype = ctypes.c_int
        result = operation(source_dir_fd if relative else -100, old, destination_dir_fd if relative else -100, new, 1)  # AT_FDCWD; RENAME_NOREPLACE
    elif sys.platform == 'darwin' and relative and hasattr(library, 'renameatx_np'):
        operation = library.renameatx_np
        operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        operation.restype = ctypes.c_int
        result = operation(source_dir_fd, old, destination_dir_fd, new, 4)  # RENAME_EXCL
    elif sys.platform == 'darwin' and not relative and hasattr(library, 'renamex_np'):
        operation = library.renamex_np
        operation.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        operation.restype = ctypes.c_int
        result = operation(old, new, 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOTSUP, _UNAVAILABLE_MESSAGE, str(destination))
    if result != 0:
        error = ctypes.get_errno()
        if error == errno.ENOSYS:
            raise OSError(errno.ENOTSUP, _ENOSYS_MESSAGE, str(destination))
        if error == errno.EINVAL and not _destination_inside_source(
                stage, destination, source_dir_fd, destination_dir_fd):
            # With RENAME_NOREPLACE, glibc can translate ENOSYS to EINVAL.
            message = _AMBIGUOUS_MESSAGE if sys.platform.startswith('linux') else _UNSUPPORTED_MESSAGE
            raise OSError(errno.ENOTSUP, message, str(destination))
        if error in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise OSError(errno.ENOTSUP, _UNSUPPORTED_MESSAGE, str(destination))
        raise OSError(error, os.strerror(error), str(destination))


def rename_no_replace_at(source_fd, source_name, destination_fd, destination_name):
    """Compatibility entry point for existing lookdev descriptor publishers."""
    return _rename_no_replace(source_name, destination_name,
                              source_dir_fd=source_fd, destination_dir_fd=destination_fd)


def windows_private_stage_supported():
    """Whether the separate native Windows handle-pinning adapter exists."""
    if __package__:
        from .atomic_windows import supported
    else:
        from atomic_windows import supported
    return supported()


def windows_private_stage(parent, **policies):
    """Context yielding ``stage.path`` and exact ``stage.publish_to(path)``.

    Windows writers and verifiers use the ordinary path only while the context
    is active, finish all I/O, then publish the held payload through its method.
    This additive platform adapter does not alter the POSIX staging defaults.
    """
    if __package__:
        from .atomic_windows import private_stage
    else:
        from atomic_windows import private_stage
    return private_stage(parent, **policies)


# New staging capabilities intentionally have a narrower platform contract than
# the legacy path-based exclusive rename above. Never silently fall back to an
# unpinned temporary pathname on an unsupported host.
from contextlib import contextmanager, ExitStack
from pathlib import Path
import re
import shutil
import tempfile
import secrets


def private_stage_fd_supported():
    """Whether POSIX can pin, list and clean private stages without procfs."""
    return (os.name == 'posix'
            and all(hasattr(os, name) for name in ('O_DIRECTORY', 'O_NOFOLLOW'))
            and all(operation in os.supports_dir_fd
                    for operation in (os.open, os.mkdir, os.stat, os.unlink, os.rmdir))
            and os.listdir in os.supports_fd
            and bool(getattr(shutil.rmtree, 'avoids_symlink_attacks', False)))


@contextmanager
def _owned_fd(descriptor, label):
    """Close once, keeping an exception from this scope primary."""
    error = None
    try:
        yield descriptor
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            os.close(descriptor)
        except BaseException as close_error:
            if error is None:
                raise
            if hasattr(error, 'add_note'):
                error.add_note(label + ' close also failed: ' + str(close_error))


def _clear_private_directory_fd(descriptor):
    # Open a fresh directory stream: dup() alone shares its directory offset.
    stream = os.open('.', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                     dir_fd=descriptor)
    with _owned_fd(stream, 'Pinned staging directory stream'):
        names = os.listdir(stream)
    for child in names:
        try:
            mode = os.stat(child, dir_fd=descriptor, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                shutil.rmtree(child, dir_fd=descriptor)
            else:
                os.unlink(child, dir_fd=descriptor)
        except FileNotFoundError:
            pass


@contextmanager
def private_stage_fd(parent_fd, *, prefix='.publish-', cleanup=True, cleanup_on_error=True):
    """Lend a private directory FD on supported POSIX systems.

    This additive adapter has no procfs requirement. All caller operations must
    use the FD, and directory publishers must publish an inner payload through
    descriptor-relative exclusive rename. Contents are cleaned relative to the
    pinned FD; the public outer basename is never removed. As with private_stage,
    same-UID hostile process isolation is outside this ownership boundary.
    The descriptor belongs to this context; callers must not close or reuse it.
    """
    if not private_stage_fd_supported():
        raise OSError(errno.ENOTSUP, 'descriptor-only private staging is unavailable')
    _validate_directory_descriptor(parent_fd)
    if not isinstance(prefix, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', prefix):
        raise ValueError('private-stage prefix must be one bounded portable filename component')
    if type(cleanup) is not bool or type(cleanup_on_error) is not bool:
        raise ValueError('private-stage cleanup policies must be booleans')
    parent_identity = os.fstat(parent_fd)
    parent = os.dup(parent_fd)
    descriptor = None
    identity = None
    body_error = None
    borrowed = None
    operation_error = None
    try:
        borrowed = os.fstat(parent)
        if (borrowed.st_dev, borrowed.st_ino) != (parent_identity.st_dev, parent_identity.st_ino):
            raise OSError(errno.ESTALE, 'private stage parent descriptor changed during acquisition')
        _validate_directory_descriptor(parent)
        for _ in range(64):
            name = prefix + secrets.token_hex(16)
            try:
                os.mkdir(name, mode=0o700, dir_fd=parent)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(errno.EEXIST, 'private stage name collision budget exhausted')
        descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                             dir_fd=parent)
        _validate_directory_descriptor(descriptor)
        identity = os.fstat(descriptor)
        if identity.st_uid != os.geteuid() or stat.S_IMODE(identity.st_mode) & 0o077:
            raise OSError(errno.EPERM, 'created private stage must be owned by this user with no group/other permissions')
        try:
            yield descriptor
        except BaseException as exc:
            body_error = exc
            raise
        finally:
            if cleanup and (body_error is None or cleanup_on_error):
                try:
                    current = os.fstat(descriptor)
                    if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino):
                        raise OSError(errno.ESTALE, 'private stage descriptor was closed and reused')
                    _clear_private_directory_fd(descriptor)
                except BaseException as cleanup_error:
                    if body_error is None:
                        raise
                    if hasattr(body_error, 'add_note'):
                        body_error.add_note('Pinned staging cleanup also failed: ' + str(cleanup_error))
    except BaseException as exc:
        operation_error = exc
        raise
    finally:
        # An ambient caller ``except`` also appears in sys.exc_info() on a
        # normal generator exit. Only this invocation's error is primary.
        primary = operation_error
        closing_errors = []
        # Never retry close(): an error may be reported after the OS has already
        # released the descriptor, and retrying could close a reused foreign FD.
        # Close the owned parent even if closing the stage itself fails.
        for owned, expected in ((descriptor, identity), (parent, borrowed)):
            if owned is None:
                continue
            try:
                current = os.fstat(owned)
                if expected is not None and (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
                    raise OSError(errno.ESTALE, 'private stage owned descriptor was closed and reused')
                os.close(owned)
            except BaseException as closing_error:
                closing_errors.append(closing_error)
        if closing_errors:
            first = primary if primary is not None else closing_errors[0]
            if hasattr(first, 'add_note'):
                for closing_error in closing_errors:
                    if closing_error is not first:
                        first.add_note('Pinned staging descriptor close also failed: ' + str(closing_error))
            if primary is None:
                raise first


def private_stage_supported():
    """Whether the tested Linux procfs + descriptor-relative adapter exists."""
    return (sys.platform.startswith('linux') and Path('/proc/self/fd').is_dir()
            and all(hasattr(os, name) for name in ('O_DIRECTORY','O_NOFOLLOW','O_NONBLOCK'))
            and os.open in os.supports_dir_fd and os.unlink in os.supports_dir_fd
            and bool(getattr(shutil.rmtree, 'avoids_symlink_attacks', False)))


def _private_support():
    if not private_stage_supported():
        raise OSError(errno.ENOTSUP, 'pinned private staging requires the tested Linux procfs/dirfd adapter')


def _validate_directory_descriptor(descriptor):
    if type(descriptor) is not int or descriptor < 0 or not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        raise ValueError('parent descriptor must identify an open directory')


@contextmanager
def _registered_directory(path):
    # The rig authority alone recognizes explicit, currently active internal
    # capabilities. Ordinary archive users need not import that subsystem.
    try:
        from rig_errors import scoped_directory_descriptor
    except ImportError:
        scoped_directory_descriptor = None
    if scoped_directory_descriptor is None:
        yield None
    else:
        with scoped_directory_descriptor(path) as descriptor:
            yield descriptor


def macos_system_path(path):
    """Canonicalize a known macOS top-level alias in an absolute path."""
    if sys.platform != 'darwin' or path.anchor != '/' or len(path.parts) < 2:
        return path
    first, *tail = path.parts[1:]
    if first not in ('etc', 'tmp', 'var'):
        return path
    target = Path('/private') / first
    try:
        link = os.readlink('/' + first)
    except OSError:
        return path
    if link in (str(target), str(target.relative_to('/'))):
        return target.joinpath(*tail)
    return path


@contextmanager
def _pinned_directory_common(path, *, search_only=False):
    """Open every existing path component without following symbolic links.

    The borrowed descriptor is valid only inside this context. Do not call
    resolve()/realpath() on a subsequent procfd capability: that discards its
    protection against namespace replacement.
    """
    with _registered_directory(path) as descriptor:
        if descriptor is not None:
            yield descriptor
            return
    path = Path(path).absolute()
    if any(part == '..' for part in path.parts):
        raise ValueError('pinned directory path must not contain parent traversal')
    path = macos_system_path(path)
    # Traversal needs only search permission. The leaf stays readable by default.
    parts = path.parts[1:]
    search = getattr(os, 'O_PATH', getattr(os, 'O_SEARCH', os.O_RDONLY))
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    leaf_access = search if search_only else os.O_RDONLY
    descriptor = os.open('/', flags | (search if parts else leaf_access))
    error = None
    try:
        for index, part in enumerate(parts, 1):
            access = leaf_access if index == len(parts) else search
            child = os.open(part, flags | access, dir_fd=descriptor)
            previous, descriptor = descriptor, child
            # Transfer ownership before closing: even if close reports failure,
            # the new descriptor is closed and the old one is never retried.
            os.close(previous)
        yield descriptor
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            os.close(descriptor)
        except BaseException as close_error:
            if error is None:
                raise
            if hasattr(error, 'add_note'):
                error.add_note('Pinned directory close also failed: ' + str(close_error))


@contextmanager
def pinned_directory(path):
    """Existing Linux path-adapter parent pinning contract."""
    _private_support()
    with _pinned_directory_common(path) as descriptor:
        yield descriptor


@contextmanager
def pinned_directory_fd(path, *, search_only=False):
    """Lend a parent directory FD on POSIX without requiring procfs paths.

    Set search_only for relative operations that need neither listing nor
    syncing the parent. This uses O_PATH or O_SEARCH where available.

    The single canonical no-follow component walk is shared with the existing
    Linux adapter. Callers retain descriptor-relative I/O on macOS; this does not
    expose an ordinary mutable path as a substitute for an FD capability.
    """
    if not private_stage_fd_supported():
        raise OSError(errno.ENOTSUP, 'descriptor-only parent pinning is unavailable')
    with _pinned_directory_common(path, search_only=search_only) as descriptor:
        yield descriptor


def _clear_private_directory(descriptor):
    # Use a new procfd directory stream on every cleanup. os.listdir(fd) may
    # share/consume a borrowed descriptor's directory offset on some filesystems.
    # Each destructive operation remains relative to this exact pinned parent.
    for child in os.listdir(Path('/proc/self/fd') / str(descriptor)):
        try:
            mode = os.stat(child, dir_fd=descriptor, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                # The fd-aware stdlib implementation verifies opened directory
                # identity and refuses symlink substitution during recursion.
                shutil.rmtree(child, dir_fd=descriptor)
            else:
                os.unlink(child, dir_fd=descriptor)
        except FileNotFoundError:
            pass


@contextmanager
def private_stage(parent_fd, *, prefix='.publish-', cleanup=True, cleanup_on_error=True):
    """Yield ``(Path('/proc/self/fd/N'), N)`` for a new pinned private directory.

    Open N immediately after creating the unpredictable mode-0700 directory,
    before any caller I/O. All caller paths must derive from the yielded procfd
    path and must retain that spelling, rather than resolve it back to a mutable
    pathname. Subprocesses using /proc/self/fd/N must inherit N explicitly through
    pass_fds and finish before context exit.

    File publishers rename a basename from N. Directory publishers create a
    fresh inner payload, verify it, then rename that payload basename from N;
    they must never rename the public outer wrapper basename. No untrusted
    callback may run between final byte verification and publication.

    Cleanup clears only contents reached through N and never removes the outer
    public basename, even after an inode comparison: stat-then-rmdir has a race
    that can delete a foreign empty replacement. The tiny empty wrapper remains
    for explicit owned maintenance. cleanup=False retains all stage contents;
    cleanup_on_error=False retains diagnostic contents only when the body raises.
    The descriptor always closes. This capability owns all private contents;
    unrelated user data must not be placed inside it and writers must finish
    before cleanup. Existing exclusive-rename default behavior is unchanged.
    """
    _private_support()
    _validate_directory_descriptor(parent_fd)
    if not isinstance(prefix, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', prefix):
        raise ValueError('private-stage prefix must be one bounded portable filename component')
    if type(cleanup) is not bool or type(cleanup_on_error) is not bool:
        raise ValueError('private-stage cleanup policies must be booleans')
    parent = os.dup(parent_fd)
    descriptor = None
    body_error = None
    try:
        parent_path = Path('/proc/self/fd') / str(parent)
        name = Path(tempfile.mkdtemp(prefix=prefix, dir=parent_path)).name
        descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        _validate_directory_descriptor(descriptor)
        identity = os.fstat(descriptor)
        if identity.st_uid != os.geteuid() or stat.S_IMODE(identity.st_mode) & 0o077:
            raise OSError(errno.EPERM, 'created private stage must be owned by this user with no group/other permissions')
        try:
            yield Path('/proc/self/fd') / str(descriptor), descriptor
        except BaseException as exc:
            body_error = exc
            raise
        finally:
            if cleanup and (body_error is None or cleanup_on_error):
                try:
                    _clear_private_directory(descriptor)
                except BaseException as cleanup_error:
                    if body_error is None:
                        raise
                    if hasattr(body_error, 'add_note'):
                        body_error.add_note('Pinned staging cleanup also failed: ' + str(cleanup_error))
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent)


def _file_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _copy_verified_file(source_fd, target_fd, expected_sha256, expected_size):
    """Copy and re-read only held regular files; all allocations are bounded."""
    import hashlib
    source_info = os.fstat(source_fd)
    if not stat.S_ISREG(source_info.st_mode) or source_info.st_size != expected_size:
        raise ValueError('verified publication requires the expected regular file size')
    original_offset = os.lseek(source_fd, 0, os.SEEK_CUR)
    try:
        os.lseek(source_fd, 0, os.SEEK_SET)
        digest = hashlib.sha256()
        count = 0
        while True:
            block = os.read(source_fd, min(65536, expected_size - count + 1))
            if not block:
                break
            count += len(block)
            if count > expected_size:
                raise ValueError('verified publication source exceeds its admitted size')
            digest.update(block)
            pending = memoryview(block)
            while pending:
                written = os.write(target_fd, pending)
                if written <= 0:
                    raise OSError(errno.EIO, 'verified publication made no write progress')
                pending = pending[written:]
        if (count != expected_size or digest.hexdigest() != expected_sha256
                or _file_identity(os.fstat(source_fd)) != _file_identity(source_info)):
            raise ValueError('verified publication source bytes or identity changed')
    finally:
        os.lseek(source_fd, original_offset, os.SEEK_SET)
    os.fsync(target_fd)
    before = os.fstat(target_fd)
    if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
        raise ValueError('verified publication payload is not the admitted regular file')
    os.lseek(target_fd, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    count = 0
    while True:
        block = os.read(target_fd, min(65536, expected_size - count + 1))
        if not block:
            break
        count += len(block)
        if count > expected_size:
            raise ValueError('verified publication payload exceeds its admitted size')
        digest.update(block)
    if (count != expected_size or digest.hexdigest() != expected_sha256
            or _file_identity(os.fstat(target_fd)) != _file_identity(before)):
        raise ValueError('verified publication payload bytes or identity changed')


class VerifiedFileCleanupError(OSError):
    """Verified bytes committed, but durability completion or cleanup failed."""
    committed = True

    def __init__(self, receipt):
        super().__init__(errno.EIO, 'verified file committed; completion or cleanup is pending')
        self.receipt = dict(receipt)


def publish_verified_file(source_fd, destination, *, expected_sha256, expected_size, max_bytes,
                          staging_parent=None, expected_parent_identity=None):
    """Exclusively publish a bounded exact copy of an already admitted file FD.

    The caller must open its source without following unsafe paths and verify
    format/provenance through that same open file. This method never reopens its
    pathname or hashes an arbitrary destination. The source must be a readable,
    seekable regular file; it is borrowed and its cursor is restored. Do not use
    the same open-file description concurrently. It remains open on all exits.

    Destination parents are pinned before copying; on POSIX a renamed parent
    receives the result through its original directory FD. The returned hash
    and byte count describe the verified copied bytes, not a later lookup of
    the mutable public destination. No callback is accepted. Namespace ownership
    has the same boundary as private stages (not hostile same-user isolation).

    Optional staging_parent keeps retained empty wrappers in a separate existing
    mutable directory on the same filesystem. Destination admission occurs first.
    expected_parent_identity=(st_dev, st_ino) rejects a different destination
    directory after pinning, before creating any staging. POSIX fsyncs its held
    destination directory after rename; completion failures carry a committed
    receipt through VerifiedFileCleanupError.
    """
    if type(source_fd) is not int or source_fd < 0:
        raise ValueError('verified publication source must be an open file descriptor')
    if not isinstance(expected_sha256, str) or not re.fullmatch('[0-9a-f]{64}', expected_sha256):
        raise ValueError('verified publication requires a lowercase SHA-256 digest')
    if (type(expected_size) is not int or type(max_bytes) is not int
            or not 0 <= expected_size <= max_bytes <= 2**40):
        raise ValueError('verified publication requires bounded nonnegative byte counts')
    destination = Path(destination).absolute()
    if '..' in destination.parts or destination.name in ('', '.', '..'):
        raise ValueError('verified publication destination cannot traverse parents')
    if staging_parent is not None:
        staging_parent = Path(staging_parent).absolute()
        if '..' in staging_parent.parts:
            raise ValueError('verified publication staging parent cannot traverse parents')
    if expected_parent_identity is not None:
        if (type(expected_parent_identity) is not tuple or len(expected_parent_identity) != 2
                or any(type(value) is not int or value < 0 for value in expected_parent_identity)):
            raise ValueError('expected parent identity must be a (device, inode) integer tuple')
    def admit_parent(info):
        if expected_parent_identity is not None and (info.st_dev, info.st_ino) != expected_parent_identity:
            raise OSError(errno.ESTALE, 'verified publication destination parent identity changed')

    receipt = {'sha256': expected_sha256, 'byte_size': expected_size}
    published = False
    windows_payload = None
    try:
        source = os.dup(source_fd)
        source_error = None
        try:
            info = os.fstat(source)
            if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
                raise ValueError('verified publication requires the expected regular file size')
            if os.name == 'nt':
                from atomic_windows import private_file, pinned_directory as windows_pinned_directory
                # Keep both destination and staging parents pinned during copying.
                with windows_pinned_directory(destination.parent) as parent:
                    admit_parent(os.stat(parent.path, follow_symlinks=False))
                    with private_file(parent.path if staging_parent is None else staging_parent) as payload:
                        windows_payload = payload
                        _copy_verified_file(source, payload.fd, expected_sha256, expected_size)
                        payload.publish_to(parent.path / destination.name)
                        published = True
            else:
                with pinned_directory_fd(destination.parent) as parent, ExitStack() as staging_contexts:
                    admitted_parent = os.fstat(parent)
                    admit_parent(admitted_parent)
                    stage_parent = parent if staging_parent is None else staging_contexts.enter_context(
                        pinned_directory_fd(staging_parent))
                    if os.fstat(stage_parent).st_dev != admitted_parent.st_dev:
                        raise OSError(errno.EXDEV, 'verified publication staging must share the destination filesystem')
                    with private_stage_fd(stage_parent, prefix='.file-') as stage:
                        payload = os.open('payload', os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                          0o600, dir_fd=stage)
                        with _owned_fd(payload, 'Verified payload'):
                            _copy_verified_file(source, payload, expected_sha256, expected_size)
                            held = os.fstat(payload)
                            named = os.stat('payload', dir_fd=stage, follow_symlinks=False)
                            if (held.st_dev, held.st_ino) != (named.st_dev, named.st_ino):
                                raise OSError(errno.ESTALE, 'verified publication payload name changed')
                            rename_no_replace_at(stage, 'payload', parent, destination.name)
                            published = True
                            # A failure after rename is a committed completion failure.
                            os.fsync(parent)
        except BaseException as exc:
            source_error = exc
            raise
        finally:
            try:
                os.close(source)
            except BaseException as close_error:
                if source_error is None:
                    raise
                if hasattr(source_error, 'add_note'):
                    source_error.add_note('Verified source close also failed: ' + str(close_error))
    except BaseException as exc:
        if published or windows_payload is not None and windows_payload.published:
            raise VerifiedFileCleanupError(receipt) from exc
        raise
    return receipt
