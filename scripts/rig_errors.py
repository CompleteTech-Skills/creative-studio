"""Versioned diagnostics and bounded I/O for the optional 3D subsystem."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import errno
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
from typing import Any, Callable, Iterator

VERSION = '1.0.0'
MAX_JSON_BYTES = 32 * 1024 * 1024
_DIRECTORY_CAPABILITIES = ContextVar('rig_internal_directory_capabilities', default=())


class RigError(ValueError):
    """An actionable, machine-readable failure; never implies output acceptance."""

    def __init__(self, code: str, message: str, *, stage: str = 'rig',
                 asset: str | None = None, expected: Any = None, observed: Any = None,
                 retryable: bool = False, correction: str = 'Correct the indicated input and retry.',
                 preserved: str | None = None):
        super().__init__(message)
        self.report = dict(code=code, stage=stage, message=message, asset=asset,
                           expected=expected, observed=observed, retryable=retryable,
                           correction=correction, preserved=preserved)


def require(condition: bool, code: str, message: str, **details: Any) -> None:
    if not condition:
        raise RigError(code, message, **details)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def sha256(path: str | Path) -> str:
    return sha256_and_size(path)[0]


def sha256_and_size(path: str | Path) -> tuple[str, int]:
    """Return the digest and byte count of the same stream."""
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        size = 0
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
            size += len(data)
        return digest.hexdigest(), size


def object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def finite_json(value: Any, depth: int = 0, *, strict_container_depth: bool = False) -> None:
    container_at_limit = strict_container_depth and depth == 64 and isinstance(value, (dict, list, tuple))
    require(depth <= 64 and not container_at_limit, 'RIG_JSON_DEPTH', 'JSON nesting exceeds 64 levels.')
    if isinstance(value, float):
        require(math.isfinite(value), 'RIG_NONFINITE', 'Numbers must be finite.')
    elif isinstance(value, dict):
        for key, child in value.items():
            require(isinstance(key, str), 'RIG_SCHEMA', 'Object keys must be strings.')
            finite_json(child, depth + 1, strict_container_depth=strict_container_depth)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite_json(child, depth + 1, strict_container_depth=strict_container_depth)


class JsonFloat(float):
    """A JSON number with its original decimal value for exact bound checks."""
    def __new__(cls, value, decimal=None):
        number = super().__new__(cls, value)
        number.decimal = Decimal.from_float(number) if decimal is None else decimal
        return number


class RoundedJsonInteger(JsonFloat):
    """Mark a parsed float whose spelling has a different value."""


def _parse_float(token: str, *, preserve_decimals=False) -> float:
    value = float(token)
    if not math.isfinite(value) or (not preserve_decimals and not value.is_integer()):
        return value
    try:
        exact = Decimal(token)
    except InvalidOperation:
        if not preserve_decimals:
            return RoundedJsonInteger(value)
        raise RigError('RIG_JSON', 'JSON number exceeds decimal limits.') from None
    if value.is_integer() and exact != Decimal.from_float(value):
        return RoundedJsonInteger(value, exact)
    return JsonFloat(value, exact) if preserve_decimals else value


def decode_json(payload: bytes | str, *, max_bytes: int | None = None,
                mark_rounded_integers: bool = False, preserve_decimals: bool = False,
                strict_container_depth: bool = False,
                parse_float: Callable[[str], float] = float) -> Any:
    if max_bytes is None:
        max_bytes = MAX_JSON_BYTES
    require(len(payload) <= max_bytes, 'RIG_LIMIT_JSON', f'JSON exceeds the {max_bytes}-byte bound.')
    if isinstance(payload, str):
        # A character count is only a lower bound for UTF-8. Count bounded
        # chunks so admission never materializes a second full encoded input.
        encoded_size = 0
        try:
            for offset in range(0, len(payload), 8192):
                encoded_size += len(payload[offset:offset+8192].encode('utf-8'))
                require(encoded_size <= max_bytes, 'RIG_LIMIT_JSON', f'JSON exceeds the {max_bytes}-byte bound.')
        except UnicodeError as exc:
            raise RigError('RIG_JSON', 'Invalid JSON: ' + str(exc)) from exc

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'RIG_JSON_DUPLICATE', 'Duplicate JSON key: ' + key)
            result[key] = value
        return result

    # Exact number checks take precedence over a caller's float conversion.
    if preserve_decimals or mark_rounded_integers:
        parse_float = partial(_parse_float, preserve_decimals=preserve_decimals)

    try:
        value = json.loads(payload, object_pairs_hook=pairs,
                           parse_float=parse_float,
                           parse_constant=lambda _: (_ for _ in ()).throw(
                               RigError('RIG_NONFINITE', 'JSON numbers must be finite.')))
    except RigError:
        # Duplicate-key/nonfinite hooks already carry their specific diagnosis.
        raise
    except (ValueError, RecursionError) as exc:
        # JSONDecodeError, UnicodeError and integer-conversion limits all reach
        # this decoder boundary as ValueError; preserve the shared report shape.
        raise RigError('RIG_JSON', 'Invalid JSON: ' + str(exc)) from exc
    finite_json(value, strict_container_depth=strict_container_depth)
    return value


def read_json_bytes(path: str | Path) -> bytes:
    path = Path(path)
    require(path.stat().st_size <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'JSON exceeds 32 MiB.', asset=path.name)
    return path.read_bytes()


def read_json(path: str | Path) -> Any:
    return decode_json(read_json_bytes(path))


def atomic_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def encode_json(value: Any) -> bytes:
    finite_json(value)
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def atomic_json(path: str | Path, value: Any) -> None:
    atomic_bytes(path, encode_json(value))


def portable_name(name: str, *, profile: str = 'default') -> str:
    """Apply the requested built-in portable path profile."""
    from portable_paths import existing_relative
    try:
        return existing_relative(name, profile=profile)
    except ValueError as exc:
        raise RigError('RIG_PATH', str(exc), asset=str(name)) from exc


class _DirectoryCapability:
    """Internal context-owned descriptor; construction never comes from metadata."""
    def __init__(self, owned_fd, borrowed_fd, identity):
        self._fd = owned_fd
        self._borrowed_fd = borrowed_fd
        self.identity = identity
        self._closed = False

    def _check(self, alias_fd=None):
        require(not self._closed, 'RIG_DIRECTORY_CLOSED', 'Directory capability has expired.')
        try:
            info = os.fstat(self._fd)
            require(stat.S_ISDIR(info.st_mode) and (info.st_dev,info.st_ino) == self.identity,
                    'RIG_DIRECTORY_CHANGED', 'Owned directory descriptor changed.')
            if alias_fd is not None and alias_fd != self._fd:
                alias = os.fstat(alias_fd)
                require(stat.S_ISDIR(alias.st_mode) and (alias.st_dev,alias.st_ino) == self.identity,
                        'RIG_DIRECTORY_CHANGED', 'Borrowed directory descriptor was reused.')
        except OSError as exc:
            raise RigError('RIG_DIRECTORY_CLOSED', 'Directory descriptor is no longer open.') from exc

    @property
    def fd(self):
        self._check()
        return self._fd

    @property
    def path(self):
        self._check()
        return Path('/proc/self/fd')/str(self._fd)


@contextmanager
def directory_capability(descriptor: int):
    """Explicitly activate an internal open-directory authority for this context.

    The caller retains ownership of descriptor. This scope owns one duplicate,
    keeps nested outer capabilities active, and never admits unrelated procfd
    strings. Workers must explicitly inherit a descriptor and enter a new scope.
    This additive internal facility is Linux/procfd-only; ordinary paths retain
    their previous behavior on every platform.
    """
    require(type(descriptor) is int and descriptor >= 0, 'RIG_DIRECTORY_FD', 'Expected an open directory descriptor.')
    require(os.name == 'posix' and os.open in os.supports_dir_fd
            and hasattr(os,'O_NOFOLLOW') and hasattr(os,'O_DIRECTORY')
            and Path('/proc/self/fd').is_dir(),
            'RIG_DIRECTORY_UNAVAILABLE', 'Descriptor capabilities require Linux directory-relative I/O and procfd.')
    owned = None; cap = None; token = None
    try:
        try:
            original = os.fstat(descriptor)
            require(stat.S_ISDIR(original.st_mode), 'RIG_DIRECTORY_FD', 'Descriptor is not a directory.')
            owned = os.dup(descriptor)
        except OSError as exc:
            raise RigError('RIG_DIRECTORY_FD', 'Expected a live directory descriptor.') from exc
        cap = _DirectoryCapability(owned,descriptor,(original.st_dev,original.st_ino))
        cap._check(descriptor)
        token = _DIRECTORY_CAPABILITIES.set((*_DIRECTORY_CAPABILITIES.get(),cap))
        yield cap
    finally:
        if token is not None:_DIRECTORY_CAPABILITIES.reset(token)
        if cap is not None:cap._closed = True
        if owned is not None:
            try:
                current = os.fstat(owned)
                # An internal caller must not close cap.fd. If it did and reused
                # that number for another object, never close the foreign object.
                # Before registration/yield, this duplicate has never been
                # exposed to callers: even a rejected borrowed-FD race leaves
                # it exclusively ours and it must be closed.
                if token is None or cap is None or (current.st_dev,current.st_ino) == cap.identity:os.close(owned)
            except OSError:
                pass


def _directory_anchor(root):
    """Match only explicitly active capabilities, with no ambient proc whitelist."""
    root = Path(root).absolute()
    parts = root.parts
    for cap in reversed(_DIRECTORY_CAPABILITIES.get()):
        for alias in (cap._fd,cap._borrowed_fd):
            prefix = (Path('/proc/self/fd')/str(alias)).parts
            if parts[:len(prefix)] != prefix:continue
            cap._check(alias)
            suffix = parts[len(prefix):]
            require(all(part not in ('.','..') and '\x00' not in part for part in suffix),
                    'RIG_PATH', 'Directory-capability descendants cannot traverse parents.')
            return cap, cap.path.joinpath(*suffix), suffix
    return None, root, ()



@contextmanager
def scoped_directory_descriptor(root: str | Path):
    """Borrow an owned directory FD only from an explicitly active capability.

    Yield None for ordinary or unregistered roots, so callers retain their
    existing strict path-opening policy. Every descendant is opened nofollow;
    this context owns and closes all duplicates, not the original capability.
    """
    cap,_,suffix = _directory_anchor(root)
    if cap is None:
        yield None
        return
    opened = []
    try:
        try:
            opened.append(os.dup(cap.fd))
            for part in suffix:
                opened.append(os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=opened[-1]))
        except OSError as exc:
            raise RigError('RIG_DIRECTORY_PATH','Capability directory descendant is missing or unsafe.') from exc
        yield opened[-1]
    finally:
        for fd in reversed(opened):os.close(fd)


def normalize_root(root: str | Path) -> Path:
    """Retain explicit scoped directory authority; otherwise use ordinary resolve."""
    cap,path,suffix = _directory_anchor(root)
    if cap is None:return path.resolve()
    opened = []
    try:
        opened.append(os.dup(cap.fd))
        for part in suffix:
            try:
                opened.append(os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=opened[-1]))
            except FileNotFoundError:
                # Like ordinary Path.resolve(), permit not-yet-created suffixes.
                # Secure creation/publication remains the caller's FD authority.
                break
    except OSError as exc:
        raise RigError('RIG_DIRECTORY_PATH','Capability root descendant is unsafe.') from exc
    finally:
        for fd in reversed(opened):os.close(fd)
    return path


def payload_io_error(exc: Exception, name: str, *, folder: bool = False) -> RigError:
    """Describe a failed system call by the payload's own name and the reason.

    The text and the file names of a system error can hold the local folder. So
    the cause is a new error of the same number. Callers clear ``__context__``
    during propagation to discard any active exception from their caller.
    ``folder`` says that the folder that holds the payload was refused.
    """
    number = getattr(exc, 'errno', None)
    if type(number) is int:
        cause = OSError(number, os.strerror(number))
    elif isinstance(exc, RuntimeError):  # Path.resolve() before Python 3.13.
        cause = OSError(errno.ELOOP, 'A symbolic link leads back to itself')
    elif isinstance(exc, OSError):
        cause = OSError(type(exc).__name__)
    else:  # A null byte or a character that the file system cannot store.
        cause = OSError(errno.EINVAL, 'Not a valid path on this system')
    subject = 'open the folder of the payload' if folder else 'read the payload'
    error = RigError('RIG_PAYLOAD_IO', f'Cannot safely {subject}: {name}: {cause.strerror or cause}', asset=name,
                     correction='Use the real path of the folder, without symbolic links, and check that you may open it.'
                     if folder else 'Resolve the reason given, such as a missing permission or a program that holds the file, then retry.')
    error.__cause__ = cause
    return error


def safe_path(root: str | Path, name: str, *, exists: bool = False, profile: str = 'default') -> Path:
    """Admit a portable name below root; refusals never show the local folder."""
    folder = True
    try:
        cap,anchored,suffix = _directory_anchor(root)
        root = anchored if cap is not None else Path(root).resolve()
        folder = False
        return _admitted_path(cap, root, suffix, name, exists, profile)
    except RigError as refused:
        refused.__context__ = None
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        if not folder and isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM):
            # A successful root resolve does not imply permission to search it.
            try:
                folder = stat.S_ISDIR(root.stat().st_mode) and not os.access(root, os.X_OK)
            except OSError as root_error:
                folder = root_error.errno in (errno.EACCES, errno.EPERM)
            except ValueError:
                pass
        refused = payload_io_error(exc, name, folder=folder)
    try:
        raise refused
    finally:
        refused.__context__ = None


def _admitted_path(cap, root, suffix, name, exists, profile):
    target = root / portable_name(name, profile=profile)
    if cap is None:
        try:
            resolved = target.resolve()
        except RuntimeError:  # A link to itself; from Python 3.13 the walk below refuses it.
            resolved = None
        require(resolved is not None, 'RIG_SYMLINK', 'Symbolic links are not portable rig assets.', asset=name)
        require(resolved.is_relative_to(root), 'RIG_PATH', 'Path escapes the asset directory.', asset=name)
    else:
        # Root descendants must also be ordinary directories, not a symlink
        # smuggled in before the separately validated payload-relative name.
        opened = []
        try:
            opened.append(os.dup(cap.fd))
            for part in suffix:
                opened.append(os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=opened[-1]))
        except OSError as exc:
            refused = RigError('RIG_DIRECTORY_PATH','Capability root descendant is missing or unsafe.',asset=name)
            number = exc.errno
            refused.__cause__ = (OSError(number, os.strerror(number)) if type(number) is int
                                 else OSError(type(exc).__name__))
        else:
            refused = None
        finally:
            for fd in reversed(opened):os.close(fd)
        if refused is not None:
            try:
                raise refused
            finally:
                refused.__context__ = None
    cursor = root
    for part in PurePosixPath(name).parts:
        cursor = cursor / part
        require(not cursor.is_symlink(), 'RIG_SYMLINK', 'Symbolic links are not portable rig assets.', asset=name)
    if exists:
        require(target.is_file(), 'RIG_MISSING_ASSET', 'Referenced regular file is missing.', asset=name)
    return target



def open_payload(root: str | Path, name: str, *, root_identity=None, profile: str = 'default',
                 buffering: int = -1):
    """Open an admitted regular payload without following replaceable parents.

    Reads remain the caller's responsibility and must be bounded. Descriptor and
    path identity are rechecked after the caller finishes. POSIX retains each
    directory descriptor; Windows checks the opened handle's canonical path.
    A system error, also one that the caller's block raises, becomes a RigError
    with the relative name and the reason, never with the local folder.
    """
    return _open_file(root, name, root_identity=root_identity, profile=profile, buffering=buffering)


def is_local_filename(name: str) -> bool:
    """Check one local filename without imposing archive portability rules."""
    if name in ('', '.', '..') or '\0' in name or Path(name).name != name:
        return False
    if os.name == 'nt':
        # Exclude devices, alternate data streams and suffixes Win32 can strip.
        reserved = os.path.isreserved(name) if hasattr(os.path, 'isreserved') else Path(name).is_reserved()
        return not reserved and ':' not in name and not name.endswith((' ', '.'))
    return True


def open_local_file(root: Path, name: str):
    """Open a single local filename with the same read guards as an archive payload."""
    try:
        require(is_local_filename(name), 'RIG_PATH', 'Expected a local filename.')
    except RigError as refused:
        refused.__context__ = None
        raise
    return _open_file(root, name, local_leaf=True)


@contextmanager
def _open_file(root, name, *, root_identity=None, profile='default', buffering=-1, local_leaf=False):
    capability,root,root_parts = _directory_anchor(root)
    if capability is None and sys.platform == 'darwin':
        if __package__:
            from .atomic_publish import macos_system_path
        else:
            from atomic_publish import macos_system_path
        root = macos_system_path(root)

    def current_stat():
        if not local_leaf:
            return safe_path(root, name, exists=True, profile=profile).stat()
        info = target.lstat()
        require(stat.S_ISREG(info.st_mode), 'RIG_PAYLOAD_TYPE', 'Expected a regular file without links.', asset=name)
        return info

    if local_leaf:
        target = root / name
    else:
        target = safe_path(root, name, exists=True, profile=profile)

    def check_root(info):
        require(root_identity is None or (info.st_dev,info.st_ino) == root_identity,
                'RIG_PAYLOAD_CHANGED','Selected source directory changed.',asset=name)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptors = []
    root_open = False
    try:
        check_root(root.stat())
        if os.open in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW'):
            directory_access = os.O_RDONLY
            if profile == 'scene3d':
                # Scene3D only searches directories for known dependency names.
                directory_access = getattr(os, 'O_PATH', getattr(os, 'O_SEARCH', os.O_RDONLY))
            directory_flags = directory_access | os.O_DIRECTORY | os.O_NOFOLLOW
            if capability is not None:
                descriptors.append(os.dup(capability.fd))
                directory_parts = root_parts
            else:
                # The known macOS alias was canonicalized above. Walk every
                # component of the selected path without following symlinks.
                descriptors.append(os.open(root.anchor, directory_flags))
                directory_parts = root.parts[1:]
            for part in directory_parts:
                descriptors.append(os.open(part, directory_flags, dir_fd=descriptors[-1]))
            check_root(os.fstat(descriptors[-1]))
            root_open = True
            if local_leaf:
                current_stat()
            parts = PurePosixPath(name).parts
            for part in parts[:-1]:
                descriptors.append(os.open(part, directory_flags, dir_fd=descriptors[-1]))
            descriptor = os.open(parts[-1], flags | os.O_NOFOLLOW, dir_fd=descriptors[-1])
        else:
            root_open = True
            if local_leaf:
                current_stat()
            descriptor = os.open(target, flags)
        with os.fdopen(descriptor, 'rb', buffering=buffering) as stream:
            before = os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode), 'RIG_PAYLOAD_TYPE',
                    'Payload must be a regular file.', asset=name)
            if os.name == 'nt':
                import ctypes
                from ctypes import wintypes
                import msvcrt
                operation = ctypes.WinDLL('kernel32', use_last_error=True).GetFinalPathNameByHandleW
                operation.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
                operation.restype = wintypes.DWORD
                buffer = ctypes.create_unicode_buffer(32768)
                length = operation(wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno())), buffer, len(buffer), 0)
                require(0 < length < len(buffer), 'RIG_PAYLOAD_PATH',
                        'Cannot verify the opened source location.', asset=name)
                actual = buffer.value
                if actual.startswith('\\\\?\\UNC\\'):
                    actual = '\\\\' + actual[8:]
                elif actual.startswith('\\\\?\\'):
                    actual = actual[4:]
                require(os.path.normcase(actual) == os.path.normcase(os.path.abspath(target)),
                        'RIG_PAYLOAD_PATH', 'Opened source was redirected.', asset=name)
            current = current_stat()
            check_root(root.stat())
            require((current.st_dev, current.st_ino) == (before.st_dev, before.st_ino),
                    'RIG_PAYLOAD_CHANGED', 'Payload changed while opening.', asset=name)
            yield stream, before
            after = os.fstat(stream.fileno())
            check_root(root.stat())
            current = current_stat()
            def fingerprint(info):
                fields = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                return fields if os.name == 'nt' else fields + (info.st_ctime_ns,)
            require(fingerprint(before) == fingerprint(after) == fingerprint(current),
                    'RIG_PAYLOAD_CHANGED', 'Payload changed during reading.', asset=name)
        return
    except RigError as refused:
        refused.__context__ = None
        raise
    except OSError as exc:
        refused = payload_io_error(exc, name, folder=not root_open)
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
    try:
        raise refused
    finally:
        refused.__context__ = None


@contextmanager
def owned_directory_fd(root_fd: int):
    """Duplicate and validate a caller-held directory descriptor for this scope."""
    require(type(root_fd) is int and root_fd >= 0, 'RIG_DIRECTORY_FD', 'Expected an open directory descriptor.')
    try:
        descriptor = os.dup(root_fd)
    except (OSError, OverflowError) as exc:
        raise RigError('RIG_DIRECTORY_FD', 'Cannot duplicate the held directory descriptor.') from exc
    try:
        try:
            directory = os.fstat(descriptor)
        except OSError as exc:
            raise RigError('RIG_DIRECTORY_FD', 'Cannot inspect the held directory descriptor.') from exc
        require(stat.S_ISDIR(directory.st_mode), 'RIG_DIRECTORY_FD', 'Descriptor must identify a directory.')
        yield descriptor
    except BaseException as primary:
        try:
            os.close(descriptor)
        except OSError as exc:
            if hasattr(primary, 'add_note'):
                primary.add_note('Held directory descriptor close also failed: ' + str(exc))
        raise
    else:
        try:
            os.close(descriptor)
        except OSError as exc:
            raise RigError('RIG_DIRECTORY_FD', 'Cannot close the held directory descriptor.') from exc


@contextmanager
def _payload_parent_fd(root, parts):
    directory = root
    try:
        for part in parts:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            previous, directory = directory, child
            if previous != root:
                os.close(previous)
        yield directory
    finally:
        if directory != root:
            os.close(directory)


@contextmanager
def open_payload_at(root_fd: int, name: str, *, profile: str = 'default'):
    """Open a regular payload beneath a borrowed directory descriptor."""
    parts = PurePosixPath(portable_name(name, profile=profile)).parts
    require(os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and os.stat in os.supports_follow_symlinks
            and all(hasattr(os, flag) for flag in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK')),
            'RIG_DIRECTORY_UNAVAILABLE', 'Descriptor-relative payload reads are unavailable.')
    parents, leaf = parts[:-1], parts[-1]
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

    def fingerprint(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    try:
        with owned_directory_fd(root_fd) as root, _payload_parent_fd(root, parents) as parent:
            selected_parent = os.fstat(parent)
            fd = os.open(leaf, flags, dir_fd=parent)
            try:
                before = os.fstat(fd)
                require(stat.S_ISREG(before.st_mode), 'RIG_PAYLOAD_TYPE',
                        'Payload must be a regular file.', asset=name)
                current = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
                require(fingerprint(before) == fingerprint(current),
                        'RIG_PAYLOAD_CHANGED', 'Payload changed while opening.', asset=name)
                with os.fdopen(fd, 'rb', closefd=False) as stream:
                    yield stream, before
                after = os.fstat(fd)
                with _payload_parent_fd(root, parents) as reopened:
                    named_parent = os.fstat(reopened)
                    require((named_parent.st_dev, named_parent.st_ino) == (selected_parent.st_dev, selected_parent.st_ino),
                            'RIG_PAYLOAD_CHANGED', 'Payload parent changed during reading.', asset=name)
                    current = os.stat(leaf, dir_fd=reopened, follow_symlinks=False)
                    require(fingerprint(before) == fingerprint(after) == fingerprint(current),
                            'RIG_PAYLOAD_CHANGED', 'Payload changed during reading.', asset=name)
            finally:
                os.close(fd)
        return
    except OSError as exc:
        refused = payload_io_error(exc, name)
    try:
        raise refused
    finally:
        refused.__context__ = None


def slug(text: str) -> str:
    value = re.sub('[^a-z0-9._-]+', '-', str(text).lower()).strip('-._')[:100]
    return value or 'character'


def job_lock_name(root: Path) -> str:
    """Return the sibling filename used by every writer of this root."""
    return '.' + root.name + '.rig.lock'


@contextmanager
def job_lock(root: str | Path) -> Iterator[None]:
    """OS locks release on process exit; the lock inode is never replaced."""
    capability,_,suffix = _directory_anchor(root)
    require(capability is None or bool(suffix), 'RIG_DIRECTORY_LOCK',
            'A writer needs a descendant root so its sibling lock stays inside directory authority. '
            'Activate the parent directory capability when writing an existing rig root.')
    root = normalize_root(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.parent / job_lock_name(root)
    require(not lock.is_symlink(), 'RIG_SYMLINK', 'Lock path cannot be a symbolic link.')
    with lock.open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            # Windows can lock a byte past EOF, so a new sidecar can stay empty.
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RigError('RIG_BUSY', 'Another writer owns this rig.', retryable=True) from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RigError('RIG_BUSY', 'Another writer owns this rig.', retryable=True) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
