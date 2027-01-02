"""Offline library foundation: transactional exact-byte registration and resolution.

A private library directory is the write trust boundary. Untrusted source trees
are read through no-follow file descriptors. Native formats retain their owners;
registration verifies bytes and evidence, never geometry or production approval.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import errno
import hashlib
import json
import math
import ntpath
import os
from pathlib import Path, PurePath, PureWindowsPath
import random
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
from typing import BinaryIO, Callable, Iterator, Literal, NoReturn, Protocol, TypeVar, cast

from asset_library_types import (AssetAnnotations, AssetFile, AssetFormat, AssetRef, AssetVersion,
                                 SceneAssetReference)

from asset_library_contracts import (MAX_FILE_BYTES, MAX_MANIFEST_BYTES,
    MAX_VERSION_BYTES, canonical_bytes, load_manifest, portable_path, validate)
from rig_errors import RigError, decode_json, object_hash

MAX_LIBRARY_BYTES = 1024 * 1024 * 1024
MAX_VERSIONS = 4096
INDEX_SCHEMA = '''
    CREATE TABLE settings(version INTEGER NOT NULL);
    INSERT INTO settings VALUES(1);
    CREATE TABLE blobs(sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL);
    CREATE TABLE versions(id TEXT NOT NULL, version TEXT NOT NULL,
        sha256 TEXT UNIQUE NOT NULL, manifest BLOB NOT NULL,
        PRIMARY KEY(id,version));
    CREATE TABLE annotations(id TEXT NOT NULL, version TEXT NOT NULL,
        revision INTEGER NOT NULL, document BLOB NOT NULL,
        PRIMARY KEY(id,version));
    CREATE TABLE asset_events(stream TEXT NOT NULL, revision INTEGER NOT NULL,
        document BLOB NOT NULL, PRIMARY KEY(stream,revision));
'''

_SourcePath = str | os.PathLike[str]
_SourcePathType = TypeVar("_SourcePathType", bound=_SourcePath)


class AssetResolver(Protocol):
    def resolve(self, reference: AssetRef) -> AssetVersion: ...
    def read_file(self, reference: AssetRef, path: str) -> bytes: ...


def _fail(code: str, message: str, path: str | Path | None = None) -> NoReturn:
    """Report a logical path as it is, but only the name of a host path."""
    asset = path.name if isinstance(path, Path) else path
    raise RigError('LIBRARY_' + code, message, asset=asset or None)


def _os_reason(exc: Exception) -> str:
    """Describe a host failure without its text, which can hold a local path."""
    if isinstance(exc, OSError):
        from atomic_publish import _publication_diagnostic
        diagnostic = _publication_diagnostic(exc)
        if diagnostic is not None:
            return diagnostic
        number = exc.errno
        return os.strerror(number) if type(number) is int else type(exc).__name__
    return type(exc).__name__


def _os_fail(code: str, message: str, exc: Exception) -> NoReturn:
    # No cause: a chained traceback would print the original host path.
    raise RigError('LIBRARY_' + code, message + ': ' + _os_reason(exc)) from None


def _sqlite_reason(exc: sqlite3.Error) -> str:
    name = getattr(exc, 'sqlite_errorname', '')
    return name if isinstance(name, str) and re.fullmatch(r'SQLITE_[A-Z0-9_]+', name) else 'SQLite error'


def _lstat(path: Path, code: str, message: str) -> os.stat_result:
    try:
        return path.lstat()
    except (OSError, ValueError) as exc:  # ValueError: not a valid host path.
        _os_fail(code, message, exc)


@contextmanager
def _typed_io(message: str) -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        _os_fail('STORAGE', message, exc)


def _bounded_integer(value: int | float, minimum: int, maximum: int, *,
                     code: str, label: str) -> int:
    """Normalize a validated numeric copy, preserving original manifest values.

    JSON Schema integer includes finite mathematically whole floating values.
    Bound comparison happens before conversion, including arbitrarily large ints.
    """
    if (type(value) not in (int, float) or value < minimum or value > maximum or
        (type(value) is float and (not math.isfinite(value) or not value.is_integer()))):
        _fail(code, label + ' must be a bounded finite integer; booleans are not integers.')
    return int(value)


@contextmanager
def _owned_stream(fd: int) -> Iterator[BinaryIO]:
    """Read ``fd`` as a stream and always close it.

    ``os.fdopen`` leaves the descriptor open when it refuses it, as for a folder.
    """
    try:
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            yield stream
    finally:
        os.close(fd)


def _windows_source_path(path: str) -> str:
    path = ntpath.normcase(path)
    if path.startswith('\\\\?\\unc\\'):
        return '\\\\' + path[8:]
    if path.startswith('\\\\?\\'):
        return path[4:]
    return path


def _windows_long_leaf_path(path: str) -> str:
    """Expand an 8.3 leaf name without resolving links."""
    import ctypes
    from ctypes import wintypes

    operation = ctypes.WinDLL('kernel32', use_last_error=True).GetLongPathNameW
    operation.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    operation.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    length = operation(path, buffer, len(buffer))
    if 0 < length < len(buffer):
        expanded = buffer.value
        if ntpath.dirname(_windows_source_path(expanded)) == ntpath.dirname(_windows_source_path(path)):
            return expanded
    return path


_POSIX_ACL_ACCESS = 'system.posix_acl_access'
_UNAVAILABLE_POSIX_ACL = object()
_ABSENT_POSIX_ACL_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ('ENODATA', 'ENOATTR', 'ENOTSUP', 'EOPNOTSUPP', 'ENOSYS', 'EINVAL')
    if hasattr(errno, name)
)


def _read_posix_acl(fd: int) -> bytes | object | None:
    """Capture the Linux POSIX access ACL from an already-open descriptor."""
    if not sys.platform.startswith('linux') or not hasattr(os, 'getxattr'):
        return None
    try:
        return os.getxattr(fd, _POSIX_ACL_ACCESS)
    except OSError as exc:
        if exc.errno in _ABSENT_POSIX_ACL_ERRNOS:
            return None
        return _UNAVAILABLE_POSIX_ACL


class _VerifiedSource(tuple):
    """(path, payload) pair carrying the opened descriptor's permission metadata."""

    mode: int
    posix_acl: bytes | object | None

    def __new__(cls, path: Path, payload: bytes, mode: int,
                posix_acl: bytes | object | None = None) -> _VerifiedSource:
        value = super().__new__(cls, (path, payload))
        value.mode = mode
        value.posix_acl = posix_acl
        return value


def _read_source_at(path: _SourcePath, limit: int | float = MAX_FILE_BYTES,
                    *, allow_empty: bool = False, allow_windows_leaf_alias: bool = False) -> tuple[Path, bytes]:
    """Reject symlink/reparse components, bound allocation, detect changed files."""
    if type(allow_empty) is not bool:
        _fail('LIMIT', 'Empty-file admission must be an explicit boolean.')
    minimum = 0 if allow_empty else 1
    limit = _bounded_integer(limit, minimum, MAX_FILE_BYTES, code='LIMIT', label='Source read bound')
    path = Path(path).absolute()
    for component in (path, *path.parents):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            _fail('SYMLINK', 'Source paths cannot contain symlinks or reparse points.', path)
        if component == path and stat.S_ISDIR(info.st_mode):
            # Keep the library's source error for directories without opening them.
            raise RigError('LIBRARY_SOURCE', 'Expected a regular file.', asset=path.name or None,
                           expected='regular file', observed='directory')
        if component == path and not stat.S_ISREG(info.st_mode):
            _fail('PAYLOAD', 'Expected a bounded regular file.', path)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    windows = sys.platform == 'win32'
    if windows:
        expected_path = os.path.abspath(path)
        if allow_windows_leaf_alias:
            # Pin the expected spelling before opening, after checking for reparse points.
            expected_path = _windows_long_leaf_path(expected_path)
    if not windows and os.name == 'posix':
        # Walk using retained directory descriptors so a concurrently replaced
        # ancestor cannot redirect an untrusted source read outside that tree.
        search = getattr(os, 'O_SEARCH', getattr(os, 'O_PATH', os.O_RDONLY))
        directory_flags = search | os.O_DIRECTORY | os.O_NOFOLLOW
        parent_fd = os.open(path.anchor, directory_flags)
        try:
            for part in path.parts[1:-1]:
                child_fd = os.open(part, directory_flags, dir_fd=parent_fd)
                os.close(parent_fd)
                parent_fd = child_fd
            fd = os.open(path.name, flags, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
    else:
        fd = os.open(path, flags)
    with _owned_stream(fd) as stream:
        if windows:
            # Check the kernel handle's normalized final location before any
            # bytes are read. This catches a raced junction/ancestor redirect.
            import ctypes
            from ctypes import wintypes
            import msvcrt
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            operation = kernel.GetFinalPathNameByHandleW
            operation.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
            operation.restype = wintypes.DWORD
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            buffer = ctypes.create_unicode_buffer(32768)
            length = operation(handle, buffer, len(buffer), 0)
            if not length or length >= len(buffer):
                _fail('PATH', 'Cannot verify the canonical source handle location.', path)
            if _windows_source_path(buffer.value) != _windows_source_path(expected_path):
                _fail('PATH', 'Source was redirected or does not use its canonical long path.', path)
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not minimum <= before.st_size <= limit:
            _fail('PAYLOAD', 'Expected a nonempty bounded regular file.', path)
        before_acl = _read_posix_acl(stream.fileno())
        payload = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        after_acl = _read_posix_acl(stream.fileno())
    if (len(payload) != before.st_size or len(payload) > limit or
        before_acl != after_acl or
        (before.st_dev, before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
        (after.st_dev, after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        _fail('CHANGED', 'Source changed during bounded reading.', path)
    if windows and allow_windows_leaf_alias:
        path = path.with_name(ntpath.basename(expected_path))
    return _VerifiedSource(path, payload, stat.S_IMODE(before.st_mode), before_acl)


def _read_source_bytes(path: _SourcePath, limit: int | float = MAX_FILE_BYTES,
                       *, allow_empty: bool = False, allow_windows_leaf_alias: bool = False) -> bytes:
    return _read_source_at(path, limit, allow_empty=allow_empty,
                           allow_windows_leaf_alias=allow_windows_leaf_alias)[1]


def read_source_at(path: _SourcePath, limit: int | float = MAX_FILE_BYTES,
                   *, allow_empty: bool = False, allow_windows_leaf_alias: bool = False) -> tuple[Path, bytes]:
    """Return the verified path and bounded bytes from the same open file."""
    resolved = None
    try:
        resolved = Path(path)
        return _read_source_at(resolved, limit, allow_empty=allow_empty,
                               allow_windows_leaf_alias=allow_windows_leaf_alias)
    except RigError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        name = resolved.name if resolved is not None else ''
        reason = _os_reason(exc)
        raise RigError('LIBRARY_SOURCE', 'Cannot safely read the source file: ' + reason,
                       asset=name or None, observed=reason) from None


def read_source_bytes(path: _SourcePath, limit: int | float = MAX_FILE_BYTES,
                      *, allow_empty: bool = False, allow_windows_leaf_alias: bool = False) -> bytes:
    """Read bounded regular bytes; empty-file admission is explicit and opt-in."""
    return read_source_at(path, limit, allow_empty=allow_empty,
                          allow_windows_leaf_alias=allow_windows_leaf_alias)[1]


def detect_format(payload: bytes, *, allow_indented_obj: bool = False) -> tuple[AssetFormat, str]:
    """Recognize headers using the historical default and an explicit OBJ profile."""
    if payload.startswith(b'glTF'): return 'glb', 'model/gltf-binary'
    if payload.startswith(b'\x89PNG\r\n\x1a\n'): return 'png', 'image/png'
    if payload.startswith(b'\xff\xd8\xff'): return 'jpeg', 'image/jpeg'
    if payload.startswith(b'RIFF') and payload[8:12] == b'WEBP': return 'webp', 'image/webp'
    if payload.lstrip().startswith((b'{', b'[')):
        try:
            value = decode_json(payload)
            if isinstance(value, dict) and isinstance(value.get('asset'), dict) and value['asset'].get('version') == '2.0':
                return 'gltf', 'model/gltf+json'
            return 'json', 'application/json'
        except (RigError, ValueError): pass
    try:
        lines = payload.decode('utf-8').splitlines()
        if any(line.startswith('v ') for line in lines) and any(line.startswith('f ') for line in lines):
            return 'obj', 'model/obj'
        if allow_indented_obj:
            needed = {'v', 'f'}
            for line in lines:
                fields = line.split(maxsplit=1)
                if len(fields) == 2:
                    needed.discard(fields[0])
                    if not needed:
                        return 'obj', 'model/obj'
    except UnicodeError: pass
    return 'binary', 'application/octet-stream'


def file_record(source: _SourcePath, path: str, role: str = 'source',
                required: bool = True, *, allow_indented_obj: bool = False) -> AssetFile:
    portable_path(path)
    payload = read_source_bytes(source, MAX_FILE_BYTES)
    fmt, mime = detect_format(payload, allow_indented_obj=allow_indented_obj)
    return AssetFile(path=path, role=role, sha256=hashlib.sha256(payload).hexdigest(),
                     bytes=len(payload), format=fmt, mime_type=mime, required=required)


def sqlite_file_uri(path: PurePath) -> str:
    """Return an absolute SQLite file URI without an authority for shares."""
    if isinstance(path, PureWindowsPath) and path.anchor.startswith(('\\\\?\\', '\\\\.\\')):
        _fail('PATH', 'Windows device namespace paths are not supported for SQLite.')
    uri = path.as_uri()
    if isinstance(path, PureWindowsPath) and path.drive.startswith('\\\\'):
        return 'file:////' + uri[len('file://'):]
    return uri


# Omit vowels and 'l' in multi-character names to avoid Windows devices
# such as CON, NUL, COM1 and LPT1. PRN is excluded separately.
_STAGE_ALPHABET = 'bcdfghjkmnpqrstvwxyz0123456789_-'
_SINGLE_STAGE_ALPHABET = _STAGE_ALPHABET + 'aeioul'


def _stage_names(length: int) -> Iterator[str]:
    """Exhaust small name spaces without repeating occupied candidates."""
    rng = random.SystemRandom()
    if length == 1:
        yield from rng.sample(_SINGLE_STAGE_ALPHABET, len(_SINGLE_STAGE_ALPHABET))
    elif length == 2:
        for first in rng.sample(_STAGE_ALPHABET, len(_STAGE_ALPHABET)):
            for second in rng.sample(_STAGE_ALPHABET, len(_STAGE_ALPHABET)):
                yield first + second
    else:
        for _ in range(256):
            yield ''.join(rng.choices(_STAGE_ALPHABET, k=length))


def _create_stage(destination: Path) -> Path:
    """Try the destination's SQLite pathname budget before longer names."""
    name = destination.name
    size = len(name.encode('utf-16-le')) // 2 if os.name == 'nt' else len(os.fsencode(name))
    excluded = {name.rstrip(' .').casefold(), name.casefold(), 'prn'}

    # Each ASCII character occupies one byte or UTF-16 unit. A shorter stage
    # could let SQLite initialize a database it cannot reopen after rename.
    for length in range(size, size + 17):
        for candidate in _stage_names(length):
            if candidate in excluded:
                continue
            stage = destination.with_name(candidate)
            try:
                stage.mkdir(mode=0o700)
            except FileExistsError:
                continue
            return stage
    _fail('ROOT', 'No free staging directory name.')


class AssetLibrary:
    """Canonical v1 registry; exact references never silently select latest.

    New libraries retain immutable canonical records and a SQLite query index.
    Writers serialize through SQLite; canonical commits precede index commits,
    and explicit recovery reconciles an interrupted split commit. Legacy stores
    retain exact bytes until explicit upgrade. The caller owns the private root.
    """
    def __init__(self, root: _SourcePath, *, create: bool = False) -> None:
        try:
            destination = Path(root).absolute()
            sqlite_file_uri(destination)  # Reject device paths before mkdir.
            if create:
                if destination.exists() or destination.is_symlink():
                    _fail('ROOT', 'Library creation requires a new directory.')
                self.root = _create_stage(destination)
            else:
                self.root = destination
        except RigError:
            raise
        except (OSError, ValueError) as exc:
            _os_fail('ROOT', 'Library root could not be ' + ('created' if create else 'located'), exc)

        self._root_identity = self._private_root_identity()
        if not create:
            self._initialize(False)
            return

        # READY precedes the durability transaction. Keep both private until
        # the final connection has committed and closed.
        from atomic_publish import _rename_no_replace
        stage = self.root
        try:
            self._initialize(True)
            if self._private_root_identity() != self._root_identity:
                _fail('ROOT', 'Library directory was replaced.')
            try:
                _rename_no_replace(stage, destination)
            except (OSError, ValueError) as exc:
                _os_fail('ROOT', 'Library root could not be published', exc)
        except BaseException:
            try:
                if self._private_root_identity() == self._root_identity:
                    shutil.rmtree(stage)
            except (RigError, OSError):
                # Preserve the original error if the stage vanished or cleanup failed.
                pass
            raise

        self.root = destination
        self.database = destination / 'library.sqlite3'
        self.storage.root = destination / 'records'
        try:
            with self._connect() as db:
                db.execute('DROP TABLE IF EXISTS creation_stage')
        except RigError:
            # Publication already succeeded; destination is openable even if
            # clearing the stage marker is interrupted.
            pass

    def _private_root_identity(self) -> tuple[int, int]:
        info = _lstat(self.root, 'ROOT', 'Library root is missing or unreadable')
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            _fail('ROOT', 'Library root must be an owned private directory.')
        if sys.platform != 'win32' and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            _fail('ROOT', 'Library root must be owned by this user with mode 0700.')
        return info.st_dev, info.st_ino

    def _is_stage_path(self, stage_name: str) -> bool:
        if self.root.name not in ('', '.', '..'):
            candidate = self.root.parent / stage_name
            try:
                info = candidate.lstat()
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                _os_fail('ROOT', 'Library directory could not be verified', exc)
            else:
                if (info.st_dev, info.st_ino) == self._root_identity:
                    return True
            if '..' not in self.root.parts:
                return False
        try:
            resolved = self.root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            _os_fail('ROOT', 'Library directory could not be verified', exc)
        try:
            info = (resolved.parent / stage_name).lstat()
        except FileNotFoundError:
            return False
        except (OSError, ValueError) as exc:
            _os_fail('ROOT', 'Library directory could not be verified', exc)
        return (info.st_dev, info.st_ino) == self._root_identity

    def _reject_unpublished_stage(self, db: sqlite3.Connection, durable_required: bool) -> None:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='creation_stage'").fetchone():
            return
        rows = db.execute('SELECT name FROM creation_stage LIMIT 2').fetchall()
        if len(rows) != 1 or not isinstance(rows[0][0], str):
            _fail('ROOT', 'Library directory is an incomplete stage.')
        stage_name = rows[0][0]
        # Only probe sibling names the creator can generate. In particular a
        # drive-relative name on Windows can escape the parent without a slash.
        alphabet = _SINGLE_STAGE_ALPHABET if len(stage_name) == 1 else _STAGE_ALPHABET
        if not stage_name or stage_name == 'prn' or any(c not in alphabet for c in stage_name):
            _fail('ROOT', 'Library directory is an incomplete stage.')
        if not durable_required or self._is_stage_path(stage_name):
            _fail('ROOT', 'Library directory is not yet published.')

    def _initialize(self, create: bool) -> None:
        self.database = self.root / 'library.sqlite3'
        if create:
            try:
                fd = os.open(self.database, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
                os.close(fd)
            except OSError as exc:
                _os_fail('DATABASE', 'Library database could not be created', exc)
            with self._connect(initial=True) as db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('CREATE TABLE creation_stage(name TEXT NOT NULL)')
                db.execute('INSERT INTO creation_stage VALUES(?)', (self.root.name,))
                db.commit()
                db.executescript(INDEX_SCHEMA)
        with self._connect() as db:
            # An opener can reach the empty file before the creator's first
            # commit. Read the marker and schema in one shared snapshot so it
            # cannot mistake a later staged schema for a legacy library.
            db.execute('BEGIN')
            durable_required = self._durable_flag(db)
            if not create:
                self._reject_unpublished_stage(db, durable_required)
            if db.execute('SELECT version FROM settings').fetchall() != [(1,)]:
                _fail('VERSION', 'Unsupported library storage schema.')
            db.commit()
            db.execute('CREATE TABLE IF NOT EXISTS asset_events(stream TEXT NOT NULL, revision INTEGER NOT NULL, document BLOB NOT NULL, PRIMARY KEY(stream,revision))')
        from asset_library_storage import Storage
        self.storage: Storage | None
        with _typed_io('Canonical storage marker is unreadable'):
            published = not create and (self.root / 'records' / 'READY').exists()
        if create:
            self.storage = Storage(self, create=True)
            self.storage.ready()
        elif published:
            self.storage = Storage(self)
            self.storage.validate_ready()
        else:
            self.storage = None
        if durable_required and not self.storage:
            _fail('DURABILITY', 'Required canonical records are missing; refusing to downgrade to legacy storage.')
        if create:
            with self._connect() as db:
                db.execute('CREATE TABLE durability(canonical INTEGER NOT NULL)')
                db.execute('INSERT INTO durability VALUES(1)')

    @contextmanager
    def _connect(self, initial: bool = False, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        info = _lstat(self.root, 'ROOT', 'Library directory is missing or unreadable')
        if ((info.st_dev, info.st_ino) != self._root_identity or not stat.S_ISDIR(info.st_mode) or
            stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400):
            _fail('ROOT', 'Library directory was replaced.')
        if sys.platform != 'win32' and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            _fail('ROOT', 'Library directory no longer has private ownership.')
        info = _lstat(self.database, 'DATABASE', 'Library database is missing or unreadable')
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
            _fail('DATABASE', 'Library database must be a regular unlinked-owned file.')
        if sys.platform != 'win32' and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            _fail('DATABASE', 'Library database must remain private to its owner.')
        # mode=rw prevents accidental recreation of a removed library database.
        uri = sqlite_file_uri(self.database) + ('?mode=ro' if read_only else '?mode=rw')
        try:
            db = sqlite3.connect(uri, uri=True, timeout=0 if read_only else 5)
        except sqlite3.Error as exc:
            raise RigError('LIBRARY_DATABASE', 'Library database could not be opened: ' + _sqlite_reason(exc)) from None
        completed = False
        try:
            db.execute('PRAGMA trusted_schema=OFF')
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA busy_timeout=0' if read_only else 'PRAGMA busy_timeout=5000')
            if not read_only:
                db.execute('PRAGMA journal_mode=DELETE')
                db.execute('PRAGMA synchronous=FULL')
            with db: yield db
            completed = True
        except sqlite3.Error:
            raise RigError('LIBRARY_STORAGE', 'Library database operation failed.') from None
        finally:
            try:
                db.close()
            except sqlite3.Error:
                if completed:
                    raise RigError('LIBRARY_STORAGE', 'Library database could not be closed.') from None

    def _begin_writer(self, db: sqlite3.Connection) -> None:
        """Acquire the writer lock before observing another handle's migration."""
        db.execute('BEGIN IMMEDIATE')
        # Migration and ordinary publication use this same SQLite lock.
        # Loading after acquisition also covers writers that waited while
        # a migration was in progress.
        self._refresh_mode(db, writer=True)

    def _begin_reader(self, db: sqlite3.Connection) -> None:
        """Take a consistent shared snapshot for self-verifying reads.

        Index rows commit only after their canonical records, so verifying a
        committed row against canonical bytes needs no writer lock; readers
        neither queue behind each other nor need a writable database. Reads
        that compare whole histories (annotations, events, status) keep the
        writer lock so an in-flight publication is not mistaken for a split.
        """
        db.execute('BEGIN')
        self._refresh_mode(db)

    @staticmethod
    def _durable_flag(db: sqlite3.Connection) -> bool:
        durable_flag = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durability'").fetchone()
        return bool(durable_flag and db.execute('SELECT canonical FROM durability').fetchone() == (1,))

    def _refresh_mode(self, db: sqlite3.Connection, *, writer: bool = False) -> None:
        # A published READY marker makes durable mode required even if the
        # migration crashed before its SQLite flag committed: a stale legacy
        # handle must never add index-only history after canonical publication.
        flagged = self._durable_flag(db)
        required = flagged or os.path.lexists(self.root / 'records' / 'READY')
        if required and self.storage is None:
            from asset_library_storage import Storage
            storage = Storage(self)
            storage.validate_ready()
            self.storage = storage
        if writer and required and not flagged and self.storage is not None:
            # A failed migration may have renamed READY before its directory
            # was synced. Seal that publication before any further write.
            self.storage.ready()

    def register(self, manifest: AssetVersion, sources: dict[str, _SourcePathType], *,
                 expected_identity_refs: list[AssetRef] | None = None,
                 expected_source_refs: list[AssetRef] | None = None,
                 before_publish: Callable[[], None] | None = None) -> AssetRef:
        """Register all inventoried logical files from explicit source paths.

        Files are always re-read and hashed; a supplied manifest never certifies
        its own payload. Missing optional inventoried files also fail this initial
        exact-byte store (optional dependency resolution is a later policy).
        Supply the identity's observed references to require that exact history
        at publication. An empty list requires a previously unused identity.
        Supplying a nonempty source history for duplication requires canonical
        storage and guards that history in the same transaction.
        A trusted caller may raise from before_publish to cancel under the
        writer lock, while all SQL writes can still be rolled back.
        """
        manifest = cast(AssetVersion, load_manifest(canonical_bytes(manifest)))
        if not isinstance(sources, dict):
            _fail('INVENTORY', 'Sources must be an explicit logical-path mapping.')
        if set(sources) != {f['path'] for f in manifest['files']}:
            _fail('INVENTORY', 'Source mapping must exactly match the file inventory.')
        payloads = {}
        for f in manifest['files']:
            payload = read_source_bytes(sources[f['path']],
                                        _bounded_integer(f['bytes'], 1, MAX_FILE_BYTES,
                                                         code='LIMIT', label='File byte count'))
            if len(payload) != f['bytes'] or hashlib.sha256(payload).hexdigest() != f['sha256']:
                _fail('HASH', 'Payload hash/size differs from the declared exact bytes.', f['path'])
            # Explicit OBJ records support the normalized adapter's full whitespace
            # grammar. Other exact records keep their historical header classification.
            header = detect_format(payload, allow_indented_obj=f['format'] == 'obj')
            if header != (f['format'], f['mime_type']):
                _fail('FORMAT', 'Payload header does not match the recorded format.', f['path'])
            payloads[f['sha256']] = payload
        identity, version = manifest['identity']['id'], manifest['version']
        reference = AssetRef(id=identity, version=version, sha256=manifest['manifest_sha256'])
        expected_history: set[tuple[str, str, str]] | None = None
        if expected_identity_refs is not None:
            if not isinstance(expected_identity_refs, list) or len(expected_identity_refs) > MAX_VERSIONS:
                _fail('REQUEST', 'Expected identity references must be a bounded list.')
            expected_history = set()
            for expected in expected_identity_refs:
                validate(expected, 'AssetRef')
                key = (expected['id'], expected['version'], expected['sha256'])
                if expected['id'] != identity or key in expected_history:
                    _fail('REQUEST', 'Expected identity references must be unique and match this identity.')
                expected_history.add(key)
        source_history = None
        if expected_source_refs is not None:
            if (not isinstance(expected_source_refs, list) or not expected_source_refs
                    or len(expected_source_refs) > MAX_VERSIONS):
                _fail('REQUEST', 'Expected source references must be a nonempty bounded list.')
            source_history = set()
            for expected in expected_source_refs:
                validate(expected, 'AssetRef')
                key = (expected['id'], expected['version'], expected['sha256'])
                if expected['id'] != expected_source_refs[0]['id'] or key in source_history:
                    _fail('REQUEST', 'Expected source references must be unique and share an identity.')
                source_history.add(key)
        with self._connect() as db:
            self._begin_writer(db)
            if source_history is not None:
                if self.storage is None:
                    _fail('DURABILITY', 'Upgrade legacy storage before duplicating assets.')
                source_id = expected_source_refs[0]['id']
                current = set(db.execute('SELECT id,version,sha256 FROM versions WHERE id=?', (source_id,)))
                if current != source_history:
                    _fail('CONFLICT', 'Source history changed after lifecycle validation; reload before duplicating.')
            if expected_history is not None:
                current = set(db.execute('SELECT id,version,sha256 FROM versions WHERE id=?', (identity,)))
                if current != expected_history:
                    _fail('CONFLICT', 'Identity history changed after lifecycle validation; reload before creating a version.')
            if db.execute('SELECT 1 FROM versions WHERE id=? AND version=?', (identity, version)).fetchone():
                _fail('IMMUTABLE', 'This asset version already exists; publish a new version.')
            if db.execute('SELECT COUNT(*) FROM versions').fetchone()[0] >= MAX_VERSIONS:
                _fail('LIMIT', 'Library version limit exceeded.')
            prior = db.execute('SELECT manifest FROM versions WHERE id=? LIMIT 1', (identity,)).fetchone()
            if prior:
                old_identity = cast(AssetVersion, load_manifest(prior[0]))['identity']
                identity_fields: tuple[Literal['namespace', 'library', 'kind', 'created_at'], ...] = (
                    'namespace', 'library', 'kind', 'created_at',
                )
                if any(old_identity[k] != manifest['identity'][k] for k in identity_fields):
                    _fail('IDENTITY', 'Stable identity cannot move namespace/library, change kind or rewrite original creation time.')
            pending = ([x['target'] for x in manifest['dependencies']] +
                       manifest['provenance']['parents'] + manifest['metadata']['style_refs'])
            visited = set()
            while pending:
                target = pending.pop()
                key = (target['id'], target['version'], target['sha256'])
                if key in visited:
                    continue
                visited.add(key)
                if len(visited) > MAX_VERSIONS:
                    _fail('LIMIT', 'Dependency closure exceeds the library version limit.')
                row = self._lookup(db, target)
                self._verify_payloads(db, row)
                pending.extend(x['target'] for x in row['dependencies'])
                pending.extend(row['provenance']['parents'])
                pending.extend(row['metadata']['style_refs'])
            total = db.execute('SELECT COALESCE(SUM(length(payload)),0) FROM blobs').fetchone()[0]
            for digest, payload in payloads.items():
                row = db.execute('SELECT payload FROM blobs WHERE sha256=? AND length(payload)=?', (digest, len(payload))).fetchone()
                exists = db.execute('SELECT 1 FROM blobs WHERE sha256=?', (digest,)).fetchone()
                if exists and not row:
                    _fail('CORRUPT', 'Existing content-addressed blob has incorrect size.')
                if row and row[0] != payload:
                    _fail('CORRUPT', 'Existing content-addressed blob is corrupt.')
                if not row:
                    total += len(payload)
                    if total > MAX_LIBRARY_BYTES: _fail('LIMIT', 'Library byte quota exceeded.')
                    db.execute('INSERT INTO blobs VALUES(?,?)', (digest, payload))
            db.execute('INSERT INTO versions VALUES(?,?,?,?)',
                       (identity, version, reference['sha256'], canonical_bytes(manifest)))
            annotations = AssetAnnotations(schema_version=1, asset=reference, revision=0,
                                           tags=[], favorite=False, note='')
            db.execute('INSERT INTO annotations VALUES(?,?,?,?)',
                       (identity, version, 0, canonical_bytes(annotations)))
            if self.storage:
                self.storage.check_projection(db, pending=(identity, version))
            if before_publish is not None:
                before_publish()
            if self.storage:
                self.storage.append(dict(schema_version=1, kind='version', value=manifest), payloads)
        return reference

    def _lookup(self, db: sqlite3.Connection, reference: AssetRef) -> AssetVersion:
        validate(reference, 'AssetRef')
        row = db.execute('SELECT sha256,manifest FROM versions WHERE id=? AND version=?',
                         (reference['id'], reference['version'])).fetchone()
        if not row: _fail('MISSING', 'The exact asset version is absent.')
        manifest = cast(AssetVersion, load_manifest(row[1]))
        if row[0] != reference['sha256'] or manifest['manifest_sha256'] != reference['sha256']:
            _fail('HASH', 'Exact version hash does not match the stored manifest.')
        if (manifest['identity']['id'], manifest['version']) != (reference['id'], reference['version']):
            _fail('IDENTITY', 'Stored identity/version is inconsistent.')
        if self.storage:
            self.storage.check_version(manifest)
        return manifest

    def _read_verified_payload(self, db: sqlite3.Connection, f: AssetFile) -> bytes:
        row = db.execute('SELECT payload FROM blobs WHERE sha256=? AND length(payload)=?', (f['sha256'], f['bytes'])).fetchone()
        if not row or len(row[0]) != f['bytes'] or hashlib.sha256(row[0]).hexdigest() != f['sha256']:
            _fail('CORRUPT', 'Required inventoried content is absent or corrupt.', f['path'])
        if self.storage:
            payload = self.storage._read(self.storage.root / 'blobs' / f['sha256'], f['bytes'])
            if payload != row[0]:
                _fail('CORRUPT', 'Canonical immutable payload differs from its verified index.', f['path'])
        return cast(bytes, row[0])

    def _verify_payloads(self, db: sqlite3.Connection, manifest: AssetVersion) -> None:
        for f in manifest['files']:
            self._read_verified_payload(db, f)

    def _read_resolved_file(self, record: AssetFile) -> bytes:
        """Recheck one file from a previously resolved manifest for staging."""
        with self._connect() as db:
            self._begin_reader(db)
            return self._read_verified_payload(db, record)

    def resolve(self, reference: AssetRef) -> AssetVersion:
        validate(reference, 'AssetRef')
        with self._connect() as db:
            self._begin_reader(db)
            visited, pending = set(), [reference]
            first = None
            while pending:
                current = pending.pop()
                key = (current['id'], current['version'], current['sha256'])
                if key in visited: continue
                visited.add(key)
                if len(visited) > MAX_VERSIONS: _fail('LIMIT', 'Dependency closure exceeds limit.')
                manifest = self._lookup(db, current)
                if first is None: first = manifest
                self._verify_payloads(db, manifest)
                pending.extend(x['target'] for x in manifest['dependencies'])
                pending.extend(manifest['provenance']['parents'])
                pending.extend(manifest['metadata']['style_refs'])
            assert first is not None  # The requested reference seeds the traversal.
            return first

    def inspect(self, reference: AssetRef, *, verify_payloads: bool = True) -> AssetVersion:
        """Read this exact version without traversing its dependency graph."""
        if type(verify_payloads) is not bool:
            _fail('REQUEST', 'verify_payloads must be boolean.')
        with self._connect() as db:
            self._begin_reader(db)
            manifest = self._lookup(db, reference)
            if verify_payloads:
                self._verify_payloads(db, manifest)
            return manifest

    def identity_references(self, identity: str) -> list[AssetRef]:
        """Verify even an empty history before a scoped lookup can fall through."""
        with self._connect() as db:
            self._begin_writer(db)
            indexed = dict(db.execute('SELECT version,sha256 FROM versions WHERE id=?', (identity,)))
            if self.storage:
                manifests, _, _ = self.storage.records()
                durable = {version: manifest['manifest_sha256']
                           for (asset_id, version), manifest in manifests.items() if asset_id == identity}
                if indexed != durable:
                    _fail('DURABILITY', 'Version index differs from durable history; run recover.')
            return [AssetRef(id=identity, version=version, sha256=digest)
                    for version, digest in indexed.items()]

    def list_references(self, *, limit: int | float = MAX_VERSIONS) -> list[AssetRef]:
        count = _bounded_integer(limit, 1, MAX_VERSIONS, code='LIMIT', label='Reference limit')
        with self._connect() as db:
            rows = db.execute('SELECT id,version,sha256 FROM versions ORDER BY id,version LIMIT ?', (count,)).fetchall()
            return [AssetRef(id=identity, version=version, sha256=digest)
                    for identity, version, digest in rows]

    def read_file(self, reference: AssetRef, path: str) -> bytes:
        portable_path(path)
        manifest = self.resolve(reference)
        f = next((x for x in manifest['files'] if x['path'] == path), None)
        if not f: _fail('MISSING', 'Logical file is not in this exact version.', path)
        with self._connect() as db:
            self._begin_reader(db)
            self._verify_payloads(db, self._lookup(db, reference))
            row = db.execute('SELECT payload FROM blobs WHERE sha256=? AND length(payload)=?', (f['sha256'], f['bytes'])).fetchone()
            if not row or len(row[0]) != f['bytes'] or hashlib.sha256(row[0]).hexdigest() != f['sha256']:
                _fail('CORRUPT', 'Payload changed during retrieval.', path)
            return cast(bytes, row[0])

    def read_own_file(self, reference: AssetRef, path: str) -> bytes:
        """Read verified own bytes; dependency admission stays with the caller."""
        portable_path(path)
        with self._connect() as db:
            self._begin_reader(db)
            manifest = self._lookup(db, reference)
            self._verify_payloads(db, manifest)
            file = next((x for x in manifest['files'] if x['path'] == path), None)
            if file is None:
                _fail('MISSING', 'Logical file is not in this exact version.', path)
            row = db.execute('SELECT payload FROM blobs WHERE sha256=?', (file['sha256'],)).fetchone()
            return cast(bytes, row[0])

    def read_own_file_payload(self, reference: AssetRef, path: str) -> bytes:
        """Verify and read one file blob without checking sibling payloads."""
        portable_path(path)
        with self._connect() as db:
            self._begin_reader(db)
            manifest = self._lookup(db, reference)
            file = next((item for item in manifest['files'] if item['path'] == path), None)
            if file is None:
                _fail('MISSING', 'Logical file is not in this exact version.', path)
            return self._read_verified_payload(db, file)

    def annotations(self, reference: AssetRef) -> AssetAnnotations:
        with self._connect() as db:
            # Canonical append precedes SQLite commit. Join the writer lock so
            # active publication cannot look like a crashed split transaction.
            self._begin_writer(db)
            self._lookup(db, reference)
            row = db.execute('SELECT document FROM annotations WHERE id=? AND version=?',
                             (reference['id'], reference['version'])).fetchone()
            if not row: _fail('CORRUPT', 'Mutable annotation record is absent.')
            result = cast(AssetAnnotations, validate(decode_json(row[0]), 'AssetAnnotations'))
            if result['asset'] != reference: _fail('CORRUPT', 'Annotation identity differs from its asset.')
            if self.storage:
                _, history, _ = self.storage.records()
                versions = [(revision, value) for (identity, version, revision), value in history.items()
                            if (identity, version) == (reference['id'], reference['version'])]
                if not versions:
                    _fail('DURABILITY', 'Canonical annotation history is missing.')
                expected = {k: v for k, v in max(versions, key=lambda x: x[0])[1].items() if k != '_checkpoint'}
                if result != expected:
                    _fail('DURABILITY', 'Annotation index differs from durable history; run recover.')
            return result

    def update_annotations(self, reference: AssetRef, *, expected_revision: int | float,
                           tags: list[str], favorite: bool, note: str) -> AssetAnnotations:
        revision = _bounded_integer(expected_revision, 0, 2**53-1,
                                    code='REVISION', label='Expected revision')
        replacement = AssetAnnotations(schema_version=1, asset=reference, revision=revision + 1,
                                       tags=tags, favorite=favorite, note=note)
        validate(replacement, 'AssetAnnotations')
        with self._connect() as db:
            self._begin_writer(db)
            self._lookup(db, reference)
            count = db.execute('UPDATE annotations SET revision=?,document=? WHERE id=? AND version=? AND revision=?',
                               (replacement['revision'], canonical_bytes(replacement), reference['id'],
                                reference['version'], revision)).rowcount
            if count != 1: _fail('CONFLICT', 'Annotation revision is stale; reload before editing.')
            if self.storage:
                # SQL has already advanced this row within the uncommitted
                # transaction; check the durable history before publication.
                self.storage.check_annotation_previous(reference, revision)
                self.storage.append(dict(schema_version=1, kind='annotations', value=replacement))
        return replacement

    def upgrade_storage(self):
        """Explicitly migrate a legacy SQLite-only library without rewriting bytes."""
        from asset_library_storage import Storage
        with self._connect() as db:
            self._begin_writer(db)
            if self.storage:
                if not self._durable_flag(db):
                    # READY was published but the flag transaction did not
                    # commit. Verify both directions, then finish migration.
                    self.storage.check_projection(db)
                    db.execute('CREATE TABLE IF NOT EXISTS durability(canonical INTEGER NOT NULL)')
                    db.execute('DELETE FROM durability')
                    db.execute('INSERT INTO durability VALUES(1)')
                return self._storage_status_locked()
            # resume completes a layout left by an interrupted earlier upgrade.
            storage = Storage(self, resume=True)
            # Validate all current records before making the durable copy.
            rows = db.execute('SELECT id,version,sha256 FROM versions ORDER BY id,version').fetchall()
            for identity, version, digest in rows:
                manifest = self._lookup(db, dict(id=identity, version=version, sha256=digest))
                self._verify_payloads(db, manifest)
            for identity, version, digest in rows:
                manifest = self._lookup(db, dict(id=identity, version=version, sha256=digest))
                blobs = {f['sha256']: db.execute('SELECT payload FROM blobs WHERE sha256=?', (f['sha256'],)).fetchone()[0] for f in manifest['files']}
                storage.append(dict(schema_version=1, kind='version', value=manifest), blobs)
                row = db.execute('SELECT document FROM annotations WHERE id=? AND version=?', (identity, version)).fetchone()
                value = validate(decode_json(row[0]), 'AssetAnnotations')
                if value['revision']:
                    # Legacy history was not retained; preserve its exact latest
                    # record with an explicit checkpoint, never invent revisions.
                    storage.append(dict(schema_version=1, kind='annotation-checkpoint', value=value))
            storage.ready()
            db.execute('CREATE TABLE IF NOT EXISTS durability(canonical INTEGER NOT NULL)')
            db.execute('DELETE FROM durability')
            db.execute('INSERT INTO durability VALUES(1)')
            self.storage = storage
        return self.storage_status()

    @classmethod
    @_typed_io('Library index could not be rebuilt')
    def rebuild_index(cls, root):
        """Restore a missing SQLite index from verified immutable records.

        Existing database files are never replaced by this operation. Use
        recover() to rebuild query rows in an existing usable SQLite database.
        """
        from atomic_publish import _rename_no_replace
        from asset_library_storage import Storage, _sync_directory
        root = Path(root).absolute()
        info = _lstat(root, 'ROOT', 'Library root is missing or unreadable')
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or
                getattr(info, 'st_file_attributes', 0) & 0x400 or
                (os.name != 'nt' and (info.st_uid != os.geteuid() or info.st_mode & 0o077))):
            _fail('ROOT', 'Index recovery requires an existing private owned library root.')
        destination = root / 'library.sqlite3'
        if destination.exists() or destination.is_symlink():
            _fail('EXISTS', 'Index recovery never overwrites an existing database.')
        instance = cls.__new__(cls)
        instance.root = root
        instance._root_identity = (info.st_dev, info.st_ino)
        storage = Storage(instance)
        instance.storage = storage
        if not (storage.root / 'READY').is_file():
            _fail('DURABILITY', 'Canonical storage migration did not finish.')
        storage.validate_ready()
        storage.ready()
        fd, name = tempfile.mkstemp(prefix='.index-recovery-', dir=root)
        os.close(fd)
        temporary = Path(name)
        try:
            from contextlib import closing
            try:
                with closing(sqlite3.connect(temporary)) as db:
                    with db:
                        db.executescript(INDEX_SCHEMA)
                        result = storage.rebuild(db)
                        db.execute('CREATE TABLE durability(canonical INTEGER NOT NULL)')
                        db.execute('INSERT INTO durability VALUES(1)')
            except sqlite3.Error as exc:
                raise RigError('LIBRARY_STORAGE', 'Library index could not be rebuilt: ' + _sqlite_reason(exc)) from None
            # Windows FlushFileBuffers requires a descriptor opened for writes.
            # SQLite is closed before syncing the complete staged index.
            with temporary.open('r+b') as stream:
                os.fsync(stream.fileno())
            _rename_no_replace(temporary, destination)
            _sync_directory(root)
        finally:
            failed = sys.exc_info()[0] is not None
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                if not failed:
                    raise
        return result

    def _storage_status_locked(self):
        if not self.storage:
            return dict(durable=False, state='legacy-sqlite', migration='upgrade_storage')
        manifests, blobs, annotations, snapshot = self.storage.materialize()
        quota = self.storage.quota_status()
        with _typed_io('Canonical staging inventory could not be scanned'):
            abandoned = len(list((self.storage.root / 'staging').iterdir()))
        return dict(durable=True, snapshot=snapshot, versions=len(manifests),
                    blobs=len(blobs), bytes=sum(map(len, blobs.values())),
                    payload_bytes=quota['payload_bytes'],
                    unreachable_bytes=quota['unreachable_bytes'],
                    record_count=quota['record_count'],
                    record_bytes=quota['record_bytes'],
                    payload_limit=quota['payload_limit'],
                    payload_remaining=quota['payload_remaining'],
                    record_limit=quota['record_limit'],
                    record_bytes_limit=quota['record_bytes_limit'],
                    record_bytes_remaining=quota['record_bytes_remaining'],
                    abandoned_staging=abandoned)

    def storage_status(self):
        with self._connect() as db:
            self._begin_writer(db)
            return self._storage_status_locked()

    def recover(self):
        with self._connect() as db:
            self._begin_writer(db)
            if not self.storage:
                _fail('DURABILITY', 'Legacy library requires explicit upgrade before canonical recovery.')
            return self.storage.rebuild(db)

    def events(self, stream):
        from asset_library_storage import validate_stream
        validate_stream(stream)
        with self._connect() as db:
            self._begin_writer(db)
            return self._events_locked(db, stream)

    def _events_locked(self, db, stream):
        rows = db.execute('SELECT revision,document FROM asset_events WHERE stream=? ORDER BY revision', (stream,)).fetchall()
        if len(rows) > 65536 or [r for r, _ in rows] != list(range(1, len(rows) + 1)):
            _fail('CORRUPT', 'Event stream is unbounded or has missing revisions.')
        result = [dict(stream=stream, revision=revision, document=decode_json(payload)) for revision, payload in rows]
        if self.storage and result != [value for value in self.storage.event_records() if value['stream'] == stream]:
            _fail('DURABILITY', 'Event index differs from durable history; run recover.')
        return result

    def append_event(self, stream, *, expected_revision, document, guard=None):
        """Optionally require another (library, stream, revision) through commit."""
        from asset_library_storage import validate_stream
        validate_stream(stream)
        expected_revision = _bounded_integer(expected_revision, 0, 65535, code='REVISION', label='Event revision')
        if not isinstance(document, dict):
            _fail('REQUEST', 'Event document must be a mapping.')
        payload = canonical_bytes(document)
        if len(payload) > 65536:
            _fail('LIMIT', 'Event document exceeds 64 KiB.')
        value = dict(stream=stream, revision=expected_revision + 1, document=decode_json(payload))
        # Root identities order reciprocal writes and collapse multiple handles
        # on one database into a single transaction.
        stores = {self._root_identity: self}
        if guard is not None:
            source, guarded_stream, observed = guard
            validate_stream(guarded_stream)
            observed = _bounded_integer(observed, 0, 65536, code='REVISION', label='Guard revision')
            source = stores.setdefault(source._root_identity, source)
        with ExitStack() as stack:
            connections = {}
            for key, store in sorted(stores.items()):
                connection = stack.enter_context(store._connect())
                store._begin_writer(connection)
                connections[key] = connection
            if guard is not None:
                history = source._events_locked(connections[source._root_identity], guarded_stream)
                if len(history) != observed:
                    _fail('CONFLICT', 'Guarded event revision is stale.')
            db = connections[self._root_identity]
            if not self.storage:
                _fail('DURABILITY', 'Upgrade legacy storage before appending durable events.')
            current = db.execute('SELECT COALESCE(MAX(revision),0) FROM asset_events WHERE stream=?', (stream,)).fetchone()[0]
            if current != expected_revision:
                _fail('CONFLICT', 'Event revision is stale.')
            durable = [r['revision'] for r in self.storage.event_records() if r['stream'] == stream]
            if max(durable, default=0) != current:
                _fail('DURABILITY', 'Recover committed event history before appending.')
            self.storage.append(dict(schema_version=1, kind='event', value=value))
            db.execute('INSERT INTO asset_events VALUES(?,?,?)', (stream, value['revision'], payload))
            # The guard may be the first connection released by ExitStack.
            db.commit()
        return value

    def analyze_gc(self):
        with self._connect() as db:
            self._begin_writer(db)
            if not self.storage:
                _fail('DURABILITY', 'Legacy library requires explicit upgrade before garbage collection.')
            return self.storage.gc_plan(db)

    def apply_gc(self, plan):
        with self._connect() as db:
            self._begin_writer(db)
            if not self.storage:
                _fail('DURABILITY', 'Legacy library requires explicit upgrade before garbage collection.')
            return self.storage.apply_gc(db, plan)

    @_typed_io('Library backup could not be completed')
    def backup(self, destination):
        """Publish a complete portable private library at a new destination."""
        from atomic_publish import _rename_no_replace
        from asset_library_storage import Storage, _sync_directory
        stage = None
        try:
            with self._connect() as db:
                self._begin_writer(db)
                if not self.storage:
                    _fail('DURABILITY', 'Upgrade legacy storage before making a canonical backup.')
                destination = Path(destination).absolute()
                if '\0' in str(destination):
                    _os_fail('PATH', 'Backup destination is invalid', ValueError())
                if destination.exists() or destination.is_symlink():
                    _fail('EXISTS', 'Backup requires a new destination.')
                try:
                    parent = destination.parent.resolve(strict=True)
                except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop before Python 3.13.
                    _os_fail('PATH', 'Backup parent directory is missing or unreadable', exc)
                destination = parent / destination.name
                manifests, blobs, annotations, snapshot = self.storage.materialize(db=db)
                versions = {(a, v): digest for a, v, digest in db.execute('SELECT id,version,sha256 FROM versions')}
                if versions != {key: value['manifest_sha256'] for key, value in manifests.items()}:
                    _fail('DURABILITY', 'Recover the split index before backing it up.')
                for key, value in annotations.items():
                    row = db.execute('SELECT document FROM annotations WHERE id=? AND version=?', key).fetchone()
                    if row is None or decode_json(row[0]) != value:
                        _fail('DURABILITY', 'Recover split annotation history before backing it up.')
                stage = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-backup-', dir=parent))
                holder = type('BackupRoot', (), {'root': stage})()
                storage = Storage(holder, create=True)
                for digest, payload in blobs.items():
                    storage._publish(storage.root / 'blobs', digest, payload)
                for path in sorted((self.storage.root / 'commits').iterdir()):
                    storage._publish(storage.root / 'commits', path.name, self.storage._read(path, 2 * 1024 * 1024))
                storage.ready()
            # Build only from copied canonical records, independently of source
            # SQLite pages and platform-local absolute names.
            cls = type(self)
            cls.rebuild_index(stage)
            receipt = dict(schema_version=1, kind='asset-library-backup', snapshot=snapshot,
                           versions=len(manifests), blobs=len(blobs), bytes=sum(map(len, blobs.values())))
            with (stage / 'backup.json').open('xb') as stream:
                stream.write(canonical_bytes(receipt))
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(stage)
            _rename_no_replace(stage, destination)
            _sync_directory(parent)
            return receipt
        finally:
            failed = sys.exc_info()[0] is not None
            try:
                if stage is not None and stage.exists():
                    shutil.rmtree(stage)
            except OSError:
                if not failed:
                    raise

    def recover_blob(self, digest, payload, *, expected_bytes):
        """Repair only a referenced damaged index blob using its exact identity."""
        expected_bytes = _bounded_integer(expected_bytes, 1, MAX_FILE_BYTES, code='LIMIT', label='Blob byte count')
        if type(payload) is not bytes or len(payload) != expected_bytes or hashlib.sha256(payload).hexdigest() != digest:
            _fail('HASH', 'Recovery requires exact expected blob bytes.')
        with self._connect() as db:
            self._begin_writer(db)
            known = False
            for row in db.execute('SELECT manifest FROM versions'):
                manifest = load_manifest(row[0])
                if any(f['sha256'] == digest and f['bytes'] == expected_bytes for f in manifest['files']):
                    known = True
            if not known:
                _fail('MISSING', 'Cannot repair a blob unreferenced by an immutable version.')
            row = db.execute('SELECT payload FROM blobs WHERE sha256=?', (digest,)).fetchone()
            if row and row[0] == payload:
                _fail('CONFLICT', 'Blob is already intact; recovery would not repair damage.')
            if self.storage:
                actual = self.storage._read(self.storage.root / 'blobs' / digest, expected_bytes)
                if actual != payload:
                    _fail('CORRUPT', 'Canonical payload is damaged; index repair cannot replace canonical evidence.')
            db.execute('INSERT OR REPLACE INTO blobs VALUES(?,?)', (digest, payload))
        return dict(sha256=digest, bytes=expected_bytes, repaired=True)

    def scene_reference(self, reference: AssetRef, path: str) -> SceneAssetReference:
        manifest = self.resolve(reference)
        self.read_file(reference, path)
        return SceneAssetReference(
            id=reference['id'], version=reference['version'], path=path,
            sha256=next(f['sha256'] for f in manifest['files'] if f['path'] == path),
            kind=manifest['identity']['kind'],
        )


def legacy_roundtrip(kind: str, payload: bytes) -> bytes:
    """Validate through native authority and return the *original* source bytes.

    This adapter registers preserved native documents; it never upgrades a
    profile into geometry or interprets a native review as library approval.
    Native IDs inside the document are deliberately not rewritten.
    """
    validate_legacy_document(kind, payload)
    return payload


def validate_legacy_document(kind: str, payload: bytes) -> dict:
    """Return the decoded original after in-memory native validation."""
    value = decode_json(payload)
    if not isinstance(value, dict):
        _fail('ADAPTER', 'Expected a native JSON object.')
    if kind == 'legacy-pet':
        from profile_spec import validate_profile
        validate_profile(value)
    elif kind == 'legacy-cast':
        from production_contracts import validate_cast
        validate_cast(value)
    elif kind == 'legacy-clip':
        # Full clip semantics depend on the owning cast and remain native.
        from production_contracts import validate_structure
        validate_structure(value, 'clip')
    elif kind == 'rig':
        from rig_contracts import validate_contract
        validate_contract(value, 'Rig')
    else:
        _fail('ADAPTER', 'Unsupported native adapter; no conversion was performed.')
    return value
