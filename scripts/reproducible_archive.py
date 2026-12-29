#!/usr/bin/env python3
"""Pack a folder into a byte-reproducible ZIP or TAR.GZ, and extract one safely.

With the same zlib build, relative names, file bytes, the owner's execute
permission and SOURCE_DATE_EPOCH determine the archive bytes. Different zlib
builds can produce different compressed bytes. Compare inventory_sha256 to
check names, contents and execute permissions across builds. Standard library only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
import errno
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import struct
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
import zlib

import atomic_publish
from atomic_publish import (_validate_publication_path, pinned_directory_fd, private_stage_fd,
                            rename_no_replace_at, windows_private_stage)
from portable_paths import existing_relative, is_windows_device_name as _is_windows_device, name_keys
from rig_errors import RigError, object_hash, open_payload, portable_name, require, safe_path

VERSION = 1
KIND = 'reproducible-archive'
STAGE = 'archive'
MAX_FILES = 10000
MAX_BYTES = 1024 * 1024 * 1024
FORMATS = {'.zip': 'zip', '.tar.gz': 'tar.gz', '.tgz': 'tar.gz'}
CHUNK = 64 * 1024
# ZIP dates cover 1980 to 2107 in steps of two seconds.
ZIP_EPOCH = 315532800
MAX_EPOCH = 4354819198
# What a damaged or hostile archive can make the standard library raise.
_MALFORMED = (zipfile.BadZipFile, tarfile.TarError, gzip.BadGzipFile, zlib.error, struct.error,
              EOFError, RuntimeError, ValueError, OverflowError, LookupError)
DEFAULT_MAX_MEMBERS = MAX_FILES
DEFAULT_MAX_BYTES = MAX_BYTES
_INVENTORY_CHUNK = 1024 * 1024
# Entries mapped to zero by the HFS+ FastUnicodeCompare table (Apple TN1150).
_HFS_IGNORABLE = re.compile(r'[\u200c-\u200f\u202a-\u202e\u206a-\u206f\ufeff]')


def _looks_like_dos_alias(part):
    # Windows can assign a numeric suffix on extraction, even when the
    # source filesystem treats the short and long spellings as distinct.
    stem, _, extension = part.partition('.')
    return (len(stem) <= 8 and len(extension) <= 3 and '.' not in extension
            and re.search(r'~[0-9]+$', stem) is not None)


def _name_keys(part):
    yield from name_keys(part)
    hfs = _HFS_IGNORABLE.sub('', part)
    yield 'hfs', unicodedata.normalize('NFD', unicodedata.normalize('NFD', hfs).casefold())


class _NameCollisions:
    def __init__(self):
        self.count = 0
        self.components = {}

    def add(self, parts):
        # Each component has one ID shared by all its alias keys. Descendants
        # can identify their parent without storing full path prefixes.
        parent = None
        for depth, part in enumerate(parts, 1):
            leaf = depth == len(parts)
            entry = node = (part, leaf, object())
            for key in _name_keys(part):
                known = self.components.setdefault((parent, key), node)
                if known is not node and (known[:2] != entry[:2] or leaf):
                    return False
                node = known
            if node is entry:
                self.count += 1
            parent = node[2]
        return True


def _limits(max_files, max_bytes):
    for value, ceiling in ((max_files, MAX_FILES), (max_bytes, MAX_BYTES)):
        require(type(value) is int and 0 < value <= ceiling, 'ARCHIVE_LIMIT',
                f'Limits are positive integers and can only be lowered from {MAX_FILES} files and {MAX_BYTES} bytes.',
                stage=STAGE)


def _container_limit(max_files, max_bytes):
    # Room for incompressible data and for each member's headers and padding.
    return max_bytes + max_bytes // 1000 + 8192 * (max_files + 8)


class _Names:
    """Admit portable NFC names that can coexist in one folder on every platform."""

    def __init__(self, max_files):
        self.max_files, self.files = max_files, 0
        self.collisions = _NameCollisions()

    def add(self, name, *, source_name=None):
        self.files += 1
        require(self.files <= self.max_files, 'ARCHIVE_LIMIT', 'Archive has too many files.',
                stage=STAGE, expected=self.max_files)
        try:
            for profile in ('default', 'scene3d'):
                portable_name(name, profile=profile)
            parts = PurePosixPath(name).parts
            valid = len(name.encode('utf-8')) <= 1024 and all(
                len(part.encode('utf-8')) <= 255 and not _looks_like_dos_alias(part) for part in parts)
        except RigError:
            valid = False
        require(valid, 'ARCHIVE_PATH', 'Names must be portable NFC relative paths without traversal.',
                asset=name, stage=STAGE)
        source_parts = source_name.split('/') if source_name not in (None, name) else parts
        require(self.collisions.add(source_parts), 'ARCHIVE_COLLISION',
                'Names collide after Unicode normalization or case folding.', asset=name, stage=STAGE)
        require(self.collisions.count <= 2 * self.max_files, 'ARCHIVE_LIMIT',
                'Archive has too many folders.', stage=STAGE)


def _format(path):
    for suffix, name in FORMATS.items():
        if path.name.lower().endswith(suffix):
            return name
    raise RigError('ARCHIVE_FORMAT', 'Name the archive .zip, .tar.gz or .tgz.', asset=path.name, stage=STAGE)


def _epoch(value):
    if value is None:
        value = os.environ.get('SOURCE_DATE_EPOCH')
    if value is None:
        return 0
    if isinstance(value, str) and re.fullmatch('[0-9]{1,10}', value):
        value = int(value)
    require(type(value) is int and 0 <= value <= MAX_EPOCH, 'ARCHIVE_EPOCH',
            f'SOURCE_DATE_EPOCH must be whole seconds from 0 to {MAX_EPOCH}.', stage=STAGE)
    return value


def _raw_path(path, *, code, allow_trailing_sep):
    raw = os.fspath(path)
    require(isinstance(raw, str), code, 'Invalid path.', stage=STAGE)
    try:
        _validate_publication_path(raw)
    except ValueError as exc:
        raise RigError(code, 'Invalid path.', stage=STAGE) from exc
    seps = tuple(sep for sep in (os.sep, os.altsep) if sep)
    require(bool(raw), code, 'Choose a path with a file or folder name.', stage=STAGE)
    if not allow_trailing_sep:
        require(not raw.endswith(seps), code, 'Choose a file path, not a directory path.', stage=STAGE)
    stripped = raw.rstrip(''.join(seps))
    leaf = os.path.basename(stripped)
    require(leaf not in ('', '.', '..'), code, 'Choose a path with a file or folder name.', stage=STAGE)
    result = Path(raw)
    require(result.name not in ('', '.', '..'), code, 'Choose a path with a file or folder name.', stage=STAGE)
    return result


def _resolve_parent(path, *, destination):
    """Only an ordinary suffix of a destination's parent may be missing."""
    parent = path.parent
    missing = []
    try:
        # Non-strict resolve can turn missing/../file or regular-file/../file
        # into a different, existing file. Check the original filesystem walk.
        while destination and parent.name and parent.name != '..' and not os.path.lexists(parent):
            missing.append(parent.name)
            parent = parent.parent
        if not parent.is_dir():
            raise NotADirectoryError()
        return parent.resolve(strict=True).joinpath(*reversed(missing), path.name)
    except (OSError, RuntimeError) as exc:
        raise RigError('ARCHIVE_DESTINATION' if destination else 'ARCHIVE_PATH',
                       'Cannot resolve the parent directory.', asset=path.name, stage=STAGE) from exc


def _portable_archive_name(name):
    portable_name(name)
    require('/' not in name, 'RIG_PATH', 'Archive filename must be a single path component.', asset=name, stage=STAGE)
    require(not _is_windows_device(name), 'RIG_PATH', 'Windows device path is unsupported.', asset=name, stage=STAGE)
    return name


def _directory_id(path):
    # On Windows DirEntry.stat() can omit the device and inode.
    info = path.stat()
    return info.st_dev, info.st_ino


def _destination_ancestors(destination):
    ancestors = set()
    for ancestor in destination.parents:
        try:
            ancestors.add(_directory_id(ancestor))
        except FileNotFoundError:
            continue
    return ancestors


def _new_destination(path, *, directory=False, portable=False):
    path = _raw_path(path, code='ARCHIVE_DESTINATION', allow_trailing_sep=directory)
    if portable:
        _portable_archive_name(path.name)
    # Descriptor-relative publication rejects separators in the destination leaf.
    require('/' not in path.name and '\\' not in path.name, 'ARCHIVE_DESTINATION',
            'Choose a single destination filename without path separators.',
            asset=path.name, stage=STAGE)
    for part in path.parts:
        size = len(part.encode('utf-16le', 'surrogatepass')) // 2 if _is_windows() else len(os.fsencode(part))
        require(size <= 255, 'ARCHIVE_DESTINATION', 'Destination component is too long.', stage=STAGE)
    if _is_windows():
        from atomic_windows import validate_destination as validate_windows_destination
        try:
            # Win32 collapses ".." before following junctions. Reject drive-relative
            # paths before anchoring to cwd so leading ".." collapses without
            # GetFullPathNameW stripping trailing dots or spaces, then recheck where
            # a junction actually leads.
            parsed = PureWindowsPath(os.fspath(path))
            require(not (parsed.drive and not parsed.root), 'ARCHIVE_DESTINATION',
                    'Windows publication paths cannot use drive-relative paths.',
                    asset=path.name, stage=STAGE)
            original = validate_windows_destination(os.path.normpath(os.path.join(os.getcwd(), path)))
            for part in PureWindowsPath(str(original)).parts[1:]:
                require(not _is_windows_device(part), 'ARCHIVE_DESTINATION',
                        'Windows publication names must be ordinary single filename components',
                        asset=path.name, stage=STAGE)
            path = _resolve_parent(path, destination=True)
            if path != original:
                validate_windows_destination(path)
                for part in PureWindowsPath(str(path)).parts[1:]:
                    require(not _is_windows_device(part), 'ARCHIVE_DESTINATION',
                            'Windows publication names must be ordinary single filename components',
                            asset=path.name, stage=STAGE)
        except RigError:
            raise
        except ValueError as exc:
            raise RigError('ARCHIVE_DESTINATION', str(exc), asset=path.name, stage=STAGE) from exc
    else:
        path = _resolve_parent(path, destination=True)
    require(not os.path.lexists(path), 'ARCHIVE_EXISTS', 'Choose a new destination; existing files are preserved.',
            asset=path.name, stage=STAGE)
    return path


def _is_windows():
    return os.name == 'nt'


def _require_staging_support():
    if _is_windows():
        if not atomic_publish.windows_private_stage_supported():
            raise OSError(errno.ENOTSUP, 'Windows handle-pinned publication is unavailable')
    elif not atomic_publish.private_stage_fd_supported():
        raise OSError(errno.ENOTSUP, 'descriptor-only private staging is unavailable')


class ArchivePublicationCleanupError(OSError):
    """The destination was published. The receipt is the normal return value."""
    committed = True

    def __init__(self, receipt):
        super().__init__(errno.EIO, 'Archive publication committed but cleanup failed.')
        self.receipt = receipt


class _Publication:
    """Keep the verified receipt through payload, staging and parent cleanup."""

    def __enter__(self):
        self.receipt = None
        return self

    def rename(self, receipt, stage_fd, parent_fd, name):
        rename_no_replace_at(stage_fd, 'payload', parent_fd, name)
        self.receipt = receipt

    def publish_windows(self, receipt, payload, destination):
        try:
            payload.publish_to(destination)
        except BaseException:
            # The inner parent pin can fail to close after the handle was renamed.
            if payload.published:
                self.receipt = receipt
            raise
        self.receipt = receipt

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None and self.receipt is not None:
            raise ArchivePublicationCleanupError(self.receipt) from exc


@contextmanager
def _owned_fd(descriptor):
    primary = None
    try:
        yield descriptor
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            os.close(descriptor)
        except OSError as close_error:
            if primary is None:
                raise
            if hasattr(primary, 'add_note'):
                primary.add_note('Descriptor close also failed: ' + str(close_error))


def _is_link(info):
    # Windows junctions are directory links reported as mount-point reparse tags.
    return (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_reparse_tag', 0)
            == getattr(stat, 'IO_REPARSE_TAG_MOUNT_POINT', None))


def _scan(root, destination, max_files):
    """Return sorted (archive name, name on disk) pairs and the number of empty folders."""
    # A bind mount can alias any source subfolder without aliasing the root.
    ancestors = _destination_ancestors(destination)
    names, found, empty, pending = _Names(max_files), [], 0, ['']
    while pending:
        folder = pending.pop()
        directory = root / folder
        require(_directory_id(directory) not in ancestors, 'ARCHIVE_DESTINATION',
                'Write the archive outside its source folder.', asset=destination.name, stage=STAGE)
        with os.scandir(directory) as entries:
            entry = None
            for entry in entries:
                relative = folder + entry.name
                info = entry.stat(follow_symlinks=False)
                require(not _is_link(info),
                        'ARCHIVE_LINK', 'Links cannot be archived.', asset=relative, stage=STAGE)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(relative + '/')
                    continue
                require(stat.S_ISREG(info.st_mode), 'ARCHIVE_TYPE', 'Only regular files can be archived.',
                        asset=relative, stage=STAGE)
                # Some filesystems return decomposed names for the same file.
                name = unicodedata.normalize('NFC', relative)
                names.add(name, source_name=relative)
                found.append((name, relative))
            empty += entry is None and bool(folder)
    require(bool(found), 'ARCHIVE_EMPTY', 'The folder has no files to archive.', stage=STAGE)
    return sorted(found), empty


class _HashingReader:
    """Read exactly the admitted size and hash what was handed out."""

    def __init__(self, stream, size):
        self.stream, self.left, self.digest = stream, size, hashlib.sha256()

    def read(self, size):
        block = self.stream.read(min(size, self.left))
        self.left -= len(block)
        self.digest.update(block)
        return block


def _zip_entry_tail(info):
    """Return bytes 24..end of a non-ZIP64 central directory entry."""
    filename = info.filename.encode('utf-8')
    return (struct.pack('<LHHHHHLL', info.file_size, len(filename), len(info.extra),
                        len(info.comment), 0, info.internal_attr, info.external_attr,
                        info.header_offset)
            + filename + info.extra + info.comment)


@contextmanager
def _zip_writer(output, epoch):
    # SOURCE_DATE_EPOCH counts POSIX seconds. The host's gmtime may apply leap seconds.
    date = (datetime(1970, 1, 1) + timedelta(seconds=epoch)).timetuple()[:6]
    with zipfile.ZipFile(output, 'w') as archive:
        def add(name, executable, size, source):
            info = zipfile.ZipInfo(name, date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
            info.file_size = size
            with archive.open(info, 'w') as target:
                shutil.copyfileobj(source, target, CHUNK)
        yield add
        if archive.filelist:
            last = archive.filelist[-1]
            # Avoid ending the central directory with a spurious ZIP64 locator
            # signature 20 bytes before the end record (for example a 16-byte
            # filename whose local header starts at offset 0x07064b50).
            while _zip_entry_tail(last)[-20:-16] == b'PK\x06\x07':
                last.comment += b' '


@contextmanager
def _tar_writer(output, epoch):
    # At level 9 every supported Python writes the same gzip header.
    with (gzip.GzipFile(filename='', mode='wb', compresslevel=9, fileobj=output, mtime=0) as compressed,
          tarfile.TarFile(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT, encoding='utf-8') as archive):
        def add(name, executable, size, source):
            # TarInfo defaults to a regular file with uid and gid 0 and no owner names.
            info = tarfile.TarInfo(name)
            info.mode, info.mtime, info.size = 0o755 if executable else 0o644, epoch, size
            archive.addfile(info, source)
        yield add


def _write_archive(output, kind, epoch, root, found, max_bytes):
    records, total = [], 0
    with (_zip_writer if kind == 'zip' else _tar_writer)(output, epoch) as add:
        for name, relative in found:
            # open_payload rejects a file that was swapped or changed meanwhile.
            with open_payload(root, relative) as (stream, info):
                require(info.st_nlink <= 1, 'ARCHIVE_LINK', 'Hard links cannot be archived.',
                        asset=relative, stage=STAGE)
                total += info.st_size
                require(total <= max_bytes, 'ARCHIVE_LIMIT', 'Files exceed the byte limit.',
                        asset=name, stage=STAGE, expected=max_bytes)
                # Windows derives this permission from the file extension.
                executable = os.name != 'nt' and bool(info.st_mode & stat.S_IXUSR)
                reader = _HashingReader(stream, info.st_size)
                add(name, executable, info.st_size, reader)
            records.append(dict(path=name, sha256=reader.digest.hexdigest(), bytes=info.st_size,
                                executable=executable))
    output.flush()
    os.fsync(output.fileno())
    return records


def _pack_folder(source, destination, *, source_date_epoch=None, max_files=MAX_FILES, max_bytes=MAX_BYTES):
    """Archive every regular file under source as the new file destination.

    The destination suffix selects the format. source_date_epoch defaults to the
    SOURCE_DATE_EPOCH environment variable, then to 1980-01-01 in a ZIP and 0 in a
    TAR. Nothing is published unless the finished archive reads back unchanged.
    """
    _limits(max_files, max_bytes)
    destination = _new_destination(destination, directory=False, portable=True)
    kind, epoch = _format(destination), _epoch(source_date_epoch)
    if kind == 'zip':
        epoch = max(epoch, ZIP_EPOCH) // 2 * 2
    try:
        raw_source = os.fspath(source)
        require(isinstance(raw_source, str) and raw_source, 'ARCHIVE_SOURCE',
                'Choose an existing folder, not a link.', stage=STAGE)
        _validate_publication_path(raw_source)
        source = Path(raw_source)
    except ValueError as exc:
        if isinstance(exc, RigError):
            raise
        raise RigError('ARCHIVE_SOURCE', 'Choose an existing folder, not a link.', stage=STAGE) from exc
    require(source.is_dir() and not _is_link(source.lstat()), 'ARCHIVE_SOURCE', 'Choose an existing folder, not a link.',
            asset=source.name, stage=STAGE)
    root = source.resolve()
    require(not destination.is_relative_to(root), 'ARCHIVE_DESTINATION', 'Write the archive outside its source folder.',
            asset=destination.name, stage=STAGE)
    found, empty = _scan(root, destination, max_files)
    _require_staging_support()
    destination.parent.mkdir(parents=True, exist_ok=True)

    def write_and_verify(fd):
        with os.fdopen(fd, 'wb', closefd=False) as output:
            records = _write_archive(output, kind, epoch, root, found, max_bytes)
        result = _read(fd, max_files, max_bytes)
        require(result['files'] == records, 'ARCHIVE_VERIFY',
                'The finished archive does not match its source.', stage=STAGE)
        return dict(result, archive=destination.name, mtime=epoch, empty_folders_omitted=empty,
                    zlib=zlib.ZLIB_RUNTIME_VERSION)

    if _is_windows():
        from atomic_windows import pinned_directory as windows_pinned_directory, private_file as windows_private_file
        try:
            with _Publication() as publication, windows_pinned_directory(destination.parent) as parent:
                with windows_private_file(parent.path) as staged:
                    result = write_and_verify(staged.fd)
                    publication.publish_windows(result, staged, parent.path / destination.name)
        except RigError:
            raise
        except ValueError as exc:
            raise RigError('ARCHIVE_DESTINATION', str(exc), stage=STAGE) from exc
    else:
        with _Publication() as publication, pinned_directory_fd(destination.parent) as parent_fd:
            with private_stage_fd(parent_fd, prefix='.archive-') as stage_fd:
                flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with _owned_fd(os.open('payload', flags, 0o666, dir_fd=stage_fd)) as payload_fd:
                    result = write_and_verify(payload_fd)
                    held = os.fstat(payload_fd)
                    named = os.stat('payload', dir_fd=stage_fd, follow_symlinks=False)
                    require(stat.S_ISREG(named.st_mode)
                            and (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino),
                            'ARCHIVE_VERIFY', 'The staged archive changed before publication.', stage=STAGE)
                    publication.rename(result, stage_fd, parent_fd, destination.name)
    return result


def _inventory_epoch():
    value = os.environ.get('SOURCE_DATE_EPOCH')
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError('SOURCE_DATE_EPOCH must be a nonnegative integer')
    result = int(value)
    try:
        date = datetime.fromtimestamp(result, timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError('SOURCE_DATE_EPOCH is out of range') from exc
    if date.year > 2107:
        raise ValueError('SOURCE_DATE_EPOCH is out of range for ZIP')
    return result


def _inventory(root, names, max_members, max_bytes):
    if not isinstance(max_members, int) or not isinstance(max_bytes, int) or max_members < 0 or max_bytes < 0:
        raise ValueError('limits must be nonnegative integers')
    if root.is_symlink() or getattr(root, 'is_junction', lambda: False)() or not root.is_dir():
        raise ValueError('root must be a directory, not a link')
    entries, collisions = [], _NameCollisions()
    total = 0
    for name in names:
        if len(entries) >= max_members:
            raise ValueError('too many archive members')
        if not isinstance(name, str) or not name or '\\' in name or '\0' in name:
            raise ValueError('member must be a portable relative path')
        parts = name.split('/')
        normalized = [unicodedata.normalize('NFC', p) for p in parts]
        canonical = '/'.join(normalized)
        if len(canonical.encode('utf-8')) > 1024:
            raise ValueError('member path is too long')
        if any(len(part.encode('utf-8')) > 255 for part in normalized):
            raise ValueError('member path component is too long')
        try:
            existing_relative(canonical)
        except ValueError as exc:
            raise ValueError('member name is not portable') from exc
        if any(_is_windows_device(part) or _looks_like_dos_alias(part) for part in normalized):
            raise ValueError('member name is not portable')
        if not collisions.add(parts):
            raise ValueError('duplicate or colliding member')
        path = root
        for part in parts:
            path = path / part
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(path, 'is_junction', lambda: False)():
                raise ValueError('links are not allowed')
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('members must be regular files')
        if info.st_nlink != 1:
            raise ValueError('links are not allowed')
        total += info.st_size
        if total > max_bytes:
            raise ValueError('archive byte limit exceeded')
        entries.append((canonical, path, info))
    return sorted(entries, key=lambda entry: entry[0])


def _copy(source, destination, size):
    remaining = size
    while remaining:
        chunk = source.read(min(_INVENTORY_CHUNK, remaining))
        if not chunk:
            raise ValueError('member changed while packing')
        destination.write(chunk)
        remaining -= len(chunk)
    if source.read(1):
        raise ValueError('member changed while packing')


def _pack_inventory(root, names, destination, format, *, max_members=DEFAULT_MAX_MEMBERS, max_bytes=DEFAULT_MAX_BYTES):
    """Write a deterministic archive, replacing destination only on success."""
    if format not in ('zip', 'tar.gz'):
        raise ValueError('format must be zip or tar.gz')
    root, destination = Path(root), Path(destination)
    epoch = _inventory_epoch()
    entries = _inventory(root, names, max_members, max_bytes)
    try:
        destination_info = destination.stat()
    except FileNotFoundError:
        destination_info = None
    if any(path.resolve() == destination.resolve() or
           (destination_info is not None and os.path.samestat(info, destination_info))
           for _, path, info in entries):
        raise ValueError('destination is an inventory member')
    zip_epoch = max(epoch if epoch is not None else 315532800, 315532800)
    date = datetime.fromtimestamp(zip_epoch, timezone.utc)
    zip_date = (date.year, date.month, date.day, date.hour, date.minute, date.second // 2 * 2)
    fd, temporary = tempfile.mkstemp(prefix='.archive-', dir=destination.parent)
    try:
        with os.fdopen(fd, 'w+b') as out:
            if format == 'zip':
                with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                    for name, path, info in entries:
                        entry = zipfile.ZipInfo(name, zip_date)
                        entry.create_system = 3
                        entry.external_attr = (stat.S_IFREG | (0o755 if info.st_mode & 0o111 else 0o644)) << 16
                        entry.compress_type = zipfile.ZIP_DEFLATED
                        entry._compresslevel = 9
                        entry.file_size = info.st_size
                        with path.open('rb') as source, z.open(entry, 'w', force_zip64=info.st_size >= zipfile.ZIP64_LIMIT) as target:
                            _copy(source, target, info.st_size)
            else:
                with gzip.GzipFile(filename='', mode='wb', fileobj=out, mtime=0, compresslevel=9) as gz:
                    with tarfile.open(fileobj=gz, mode='w|', format=tarfile.PAX_FORMAT) as tar:
                        for name, path, info in entries:
                            entry = tarfile.TarInfo(name)
                            entry.size = info.st_size
                            entry.mode = 0o755 if info.st_mode & 0o111 else 0o644
                            entry.uid = entry.gid = 0
                            entry.uname = entry.gname = ''
                            entry.mtime = epoch if epoch is not None else 0
                            with path.open('rb') as source:
                                tar.addfile(entry, source)
                                if source.read(1):
                                    raise ValueError('member changed while packing')
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def pack(*args, **kwargs):
    """Pack a folder or an explicit inventory.

    pack(source, destination) creates a new archive and returns its verified
    receipt. The destination suffix selects the format. Keyword options are
    source_date_epoch, max_files and max_bytes.

    pack(root, names, destination, format) writes the given relative POSIX
    names as ZIP ('zip') or TAR.GZ ('tar.gz') and returns None. It replaces a
    destination on success and accepts max_members and max_bytes. Inputs must
    remain unchanged during packing.
    """
    if len(args) > 2 or {'root', 'names', 'format'} & kwargs.keys():
        return _pack_inventory(*args, **kwargs)
    return _pack_folder(*args, **kwargs)


def _check_zip_directory(stream, max_files):
    """Count the directory entries before zipfile builds an object for each one."""
    def valid(condition):
        require(condition, 'ARCHIVE_INVALID', 'Malformed or unsupported ZIP directory.', stage=STAGE)
    locator_size, end_size, max_comment = 20, 22, 65535
    tail_size = locator_size + end_size + max_comment
    length = stream.seek(0, os.SEEK_END)
    start = stream.seek(max(0, length - tail_size))
    tail = stream.read(tail_size)
    # Match zipfile._EndRecData: check the fixed 22-byte commentless record first
    # so the signature inside a field (such as directory offset 0x06054b50) is not chosen.
    if (len(tail) >= end_size and tail.startswith(b'PK\x05\x06', len(tail) - end_size)
            and tail.endswith(b'\x00\x00')):
        end = len(tail) - end_size
    else:
        end = tail.rfind(b'PK\x05\x06')
    # A ZIP64 locator would send zipfile to another directory than the one checked here.
    valid(end >= 0 and end + end_size <= len(tail)
          and (end < locator_size or not tail.startswith(b'PK\x06\x07', end - locator_size)))
    disk, directory_disk, disk_count, count, size, offset, comment = struct.unpack_from('<4H2LH', tail, end + 4)
    valid(disk == directory_disk == 0 and disk_count == count and end + end_size + comment == len(tail)
          and offset + size == start + end)
    directory_limit = 8192 * max_files
    require(size <= directory_limit, 'ARCHIVE_LIMIT', 'ZIP directory exceeds its byte limit.',
            stage=STAGE, expected=directory_limit)
    actual = 0
    while size:
        stream.seek(offset)
        header = stream.read(46)
        valid(len(header) == 46 and header[:4] == b'PK\x01\x02')
        entry = 46 + sum(struct.unpack_from('<3H', header, 28))
        valid(entry <= size)
        offset, size, actual = offset + entry, size - entry, actual + 1
        require(actual <= max_files, 'ARCHIVE_LIMIT', 'Archive has too many files.', stage=STAGE, expected=max_files)
    valid(actual == count)


def _check_zip_header(stream, info):
    """zipfile takes the method, flags, sizes and CRC from the directory alone."""
    def valid(condition):
        require(condition, 'ARCHIVE_INVALID', 'ZIP member metadata disagrees with the directory.',
                asset=info.orig_filename, stage=STAGE)

    stream.seek(info.header_offset)
    flags, method, crc, compressed, size, name_len, extra_len = struct.unpack('<6xHH4xLLLHH', stream.read(30))
    valid(flags == info.flag_bits and method == info.compress_type)
    data_start = stream.tell() + name_len + extra_len
    deferred = bool(flags & 8)

    def matches(value, expected):
        # Streaming writers may leave a zero until the data descriptor.
        return value == expected or (deferred and value == 0)

    # A small ZIP can still use a ZIP64 local header. Its extra field holds
    # both sizes, so check any explicit fixed size before replacing the pair.
    extended = 0xffffffff in (size, compressed)
    if extended:
        valid(size == 0xffffffff or matches(size, info.file_size))
        valid(compressed == 0xffffffff or matches(compressed, info.compress_size))
        stream.seek(name_len, os.SEEK_CUR)
        extra = stream.read(extra_len)
        offset = 0
        while offset < len(extra):
            tag, length = struct.unpack_from('<HH', extra, offset)
            offset += 4
            valid(offset + length <= len(extra))
            if tag == 1:
                valid(length >= 16)
                size, compressed = struct.unpack_from('<QQ', extra, offset)
                break
            offset += length
        else:
            valid(False)
    valid(matches(crc, info.CRC) and matches(size, info.file_size) and matches(compressed, info.compress_size))
    if deferred:
        # Streaming writers defer the final values to a descriptor. Its
        # signature is optional, and can also occur as a legitimate CRC.
        stream.seek(data_start + info.compress_size)
        expected = struct.pack('<LQQ' if extended else '<LLL', info.CRC, info.compress_size, info.file_size)
        descriptor = stream.read(len(expected) + 4)
        valid(descriptor.startswith(expected) or descriptor == b'PK\x07\x08' + expected)


def _zip_members(stream, max_files, _):
    _check_zip_directory(stream, max_files)
    with zipfile.ZipFile(stream) as archive:
        members = archive.infolist()
        require(not members or min(info.header_offset for info in members) == 0, 'ARCHIVE_INVALID',
                'Data precedes the ZIP.', stage=STAGE)
        require(len({info.header_offset for info in members}) == len(members), 'ARCHIVE_INVALID',
                'ZIP members share their data.', stage=STAGE)
        for info in members:
            mode = info.external_attr >> 16
            require(stat.S_IFMT(mode) in (0, stat.S_IFREG) and not info.external_attr & 0x10
                    and not info.flag_bits & 1
                    and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                    'ARCHIVE_TYPE', 'Only plain regular files can be extracted.', asset=info.orig_filename, stage=STAGE)
            _check_zip_header(stream, info)
            # Give zipfile one byte of room to detect output beyond the declared size.
            size = info.file_size
            info.file_size = size + 1
            # zipfile rewrites separators and cuts names at NUL; judge the stored name.
            with archive.open(info) as source:
                yield info.orig_filename, bool(mode & stat.S_IXUSR), size, source
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    # ZipExtFile treats input exhaustion as EOF even for an unfinished stream.
                    inflater = source._decompressor
                    require(inflater.eof and not inflater.unused_data and source._compress_left == 0,
                            'ARCHIVE_INVALID', 'DEFLATE stream does not match its compressed size.',
                            asset=info.orig_filename, stage=STAGE)


class _TarStream:
    """Forward-only view that bounds each read and the whole decompressed stream."""

    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit
        self.last_block = b''
        self.local_header_bytes = 0
        self.global_header_bytes = 0

    def tell(self):
        return self.stream.tell()

    def read(self, size):
        # tarfile reads a whole extended header at once, whatever size it claims.
        require(0 <= size <= CHUNK, 'ARCHIVE_INVALID', 'Unsupported TAR header size.', stage=STAGE)
        block = self.stream.read(size)
        require(self.tell() <= self.limit, 'ARCHIVE_LIMIT', 'Archive expands beyond its limit.', stage=STAGE)
        self.last_block = block
        return block

    def seek(self, position):
        require(position >= self.tell(), 'ARCHIVE_INVALID', 'Malformed TAR member size.', stage=STAGE)
        while position > self.tell() and self.read(min(CHUNK, position - self.tell())):
            pass

    def charge_header(self, size, *, global_header):
        # Global PAX records can remain in memory after their member is read.
        if global_header:
            self.global_header_bytes += size
        else:
            self.local_header_bytes += size
        require(self.local_header_bytes + self.global_header_bytes <= CHUNK + tarfile.BLOCKSIZE,
                'ARCHIVE_INVALID', 'Unsupported TAR extended header size.', stage=STAGE)


class _TarInfo(tarfile.TarInfo):
    """Apply the extended metadata policy before tarfile reads or expands it."""

    def _proc_member(self, archive):
        if self.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                         tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
            require(self.size >= 0, 'ARCHIVE_INVALID', 'Malformed TAR extended header size.', stage=STAGE)
            archive.fileobj.charge_header(tarfile.BLOCKSIZE + self._block(self.size),
                                          global_header=self.type == tarfile.XGLTYPE)
        return super()._proc_member(archive)

    # These are tarfile's extent parsers for old GNU and each PAX sparse format.
    def _reject_sparse(self, *_):
        raise RigError('ARCHIVE_TYPE', 'Sparse TAR members cannot be extracted.', asset=self.name, stage=STAGE)

    _proc_sparse = _proc_gnusparse_00 = _proc_gnusparse_01 = _proc_gnusparse_10 = _reject_sparse


def _tar_members(stream, max_files, max_bytes):
    with gzip.GzipFile(fileobj=stream, mode='rb') as expanded:
        bounded = _TarStream(expanded, _container_limit(max_files, max_bytes))
        with tarfile.TarFile(fileobj=bounded, mode='r', encoding='utf-8', tarinfo=_TarInfo) as archive:
            while (info := archive.next()) is not None:
                archive.members.clear()
                bounded.local_header_bytes = 0
                pax = info.pax_headers
                require(info.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not info.issparse() and info.size >= 0
                        and not any(key.startswith('GNU.sparse.') for key in pax)
                        and pax.get('SCHILY.filetype') != 'sparse',
                        'ARCHIVE_TYPE', 'Only plain regular files can be extracted.', asset=info.name, stage=STAGE)
                # tarfile strips terminal slashes and substitutes zero for a bad PAX size.
                require(pax.get('path', info.name) == info.name, 'ARCHIVE_PATH',
                        'TAR path was rewritten.', asset=info.name, stage=STAGE)
                if 'size' in pax:
                    require(re.fullmatch('[0-9]+', pax['size']) and int(pax['size']) == info.size,
                            'ARCHIVE_INVALID', 'Invalid TAR size.', asset=info.name, stage=STAGE)
                with archive.extractfile(info) as source:
                    yield info.name, bool(info.mode & stat.S_IXUSR), info.size, source
            # tarfile stops on a damaged later header as if it reached the end.
            require(bounded.last_block == bytes(tarfile.BLOCKSIZE), 'ARCHIVE_INVALID',
                    'TAR is missing a full zero end block.', stage=STAGE)
        # Reaching the end checks the gzip CRC and finds data hidden behind the end marker.
        while block := bounded.read(CHUNK):
            require(not block.strip(b'\0'), 'ARCHIVE_INVALID', 'Data follows the end of the TAR.', stage=STAGE)


def _remove_tree_fd(root_fd, name):
    """Remove a staged file or directory tree relative to root_fd (Python 3.10+)."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def open_dir(parent_fd, part):
        info = os.stat(part, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode):
            return None
        descriptor = os.open(part, dir_flags, dir_fd=parent_fd)
        try:
            opened = os.fstat(descriptor)
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise OSError(errno.ESTALE, 'Staged directory changed during cleanup.', part)
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def open_parent(parts):
        current = root_fd
        try:
            for part in parts:
                child = open_dir(current, part)
                if child is None:
                    raise FileNotFoundError(errno.ENOENT, 'Staged directory disappeared during cleanup.', part)
                previous, current = current, child
                if previous != root_fd:
                    os.close(previous)
            return current
        except BaseException:
            if current != root_fd:
                os.close(current)
            raise

    stack = [((name,), False)]
    while stack:
        parts, visited = stack.pop()
        try:
            parent_fd = open_parent(parts[:-1])
        except FileNotFoundError:
            continue
        try:
            leaf = parts[-1]
            if visited:
                try:
                    os.rmdir(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                continue
            try:
                child_fd = open_dir(parent_fd, leaf)
            except FileNotFoundError:
                continue
            if child_fd is None:
                try:
                    os.unlink(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                continue
            subdirs = []
            try:
                for child in os.listdir(child_fd):
                    try:
                        info = os.stat(child, dir_fd=child_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        subdirs.append(child)
                    else:
                        try:
                            os.unlink(child, dir_fd=child_fd)
                        except FileNotFoundError:
                            pass
            finally:
                os.close(child_fd)
            if not subdirs:
                try:
                    os.rmdir(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
            else:
                stack.append((parts, True))
                for child in subdirs:
                    stack.append((parts + (child,), False))
        finally:
            if parent_fd != root_fd:
                os.close(parent_fd)


def _open_stage_file_fd(root_fd, name, executable):
    parts = PurePosixPath(name).parts
    directory = root_fd
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, dir_fd=directory)
            except FileExistsError:
                pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            previous, directory = directory, child
            if previous != root_fd:
                os.close(previous)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, 'O_BINARY', 0)
        descriptor = os.open(parts[-1], flags, 0o755 if executable else 0o644, dir_fd=directory)
        try:
            return os.fdopen(descriptor, 'wb')
        except BaseException:
            os.close(descriptor)
            raise
    finally:
        if directory != root_fd:
            os.close(directory)


def _unpack(members, stream, max_files, max_bytes, target):
    """Check every member and return the inventory; write files only if target is given."""
    names, records, total = _Names(max_files), [], 0
    for name, executable, size, source in members(stream, max_files, max_bytes):
        names.add(name)
        total += size
        require(total <= max_bytes, 'ARCHIVE_LIMIT', 'Files exceed the byte limit.', asset=name, stage=STAGE,
                expected=max_bytes)
        output = None
        if target is not None:
            if type(target) is int:
                output = _open_stage_file_fd(target, name, executable)
            else:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                # The umask applies, as it does to any other new file.
                output = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0),
                                           0o755 if executable else 0o644), 'wb')
        digest, written = hashlib.sha256(), 0
        try:
            while block := source.read(CHUNK):
                written += len(block)
                require(written <= size, 'ARCHIVE_INVALID', 'Member is longer than declared.', asset=name, stage=STAGE)
                digest.update(block)
                if output is not None:
                    output.write(block)
        finally:
            if output is not None:
                output.close()
        require(written == size, 'ARCHIVE_INVALID', 'Member is shorter than declared.', asset=name, stage=STAGE)
        records.append(dict(path=name, sha256=digest.hexdigest(), bytes=size, executable=executable))
    require(bool(records), 'ARCHIVE_EMPTY', 'The archive has no files.', stage=STAGE)
    return sorted(records, key=lambda record: record['path'])


@contextmanager
def _open_archive_fd(descriptor):
    """Borrow an already-open regular file descriptor and verify it stays unchanged."""
    os.lseek(descriptor, 0, os.SEEK_SET)
    before = os.fstat(descriptor)
    require(stat.S_ISREG(before.st_mode), 'RIG_PAYLOAD_TYPE', 'Payload must be a regular file.',
            asset='payload', stage=STAGE)

    def fingerprint(info):
        fields = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        return fields if os.name == 'nt' else fields + (info.st_ctime_ns,)

    with os.fdopen(descriptor, 'rb', closefd=False) as stream:
        yield stream, before
    after = os.fstat(descriptor)
    require(fingerprint(before) == fingerprint(after), 'RIG_PAYLOAD_CHANGED',
            'Payload changed during reading.', asset='payload', stage=STAGE)


def _read(path, max_files, max_bytes, *, target=None, expected=None):
    if type(path) is int:
        name, opener = 'payload', _open_archive_fd(path)
    else:
        name, opener = _portable_archive_name(path.name), open_payload(path.parent, path.name)
    # One open file is hashed and unpacked, and open_payload rejects changes to it.
    with opener as (stream, info):
        require(info.st_size <= _container_limit(max_files, max_bytes), 'ARCHIVE_LIMIT',
                'Archive file is too large.', asset=name, stage=STAGE)
        digest = hashlib.sha256()
        while block := stream.read(CHUNK):
            digest.update(block)
        digest = digest.hexdigest()
        require(expected in (None, digest), 'ARCHIVE_HASH', 'Archive does not match the expected SHA-256.',
                asset=name, stage=STAGE, expected=expected, observed=digest)
        stream.seek(0)
        kind, members = ('tar.gz', _tar_members) if stream.read(2) == b'\x1f\x8b' else ('zip', _zip_members)
        stream.seek(0)
        try:
            records = _unpack(members, stream, max_files, max_bytes, target)
        except RigError:
            raise
        except _MALFORMED as exc:
            raise RigError('ARCHIVE_INVALID', 'Damaged or unsupported archive: ' + str(exc),
                           asset=name, stage=STAGE) from exc
    # inventory_sha256 identifies the content whatever the format or zlib build.
    return dict(ok=True, schema_version=VERSION, kind=KIND, archive=name, format=kind, sha256=digest,
                bytes=info.st_size, inventory_sha256=object_hash(records), files=records)


def extract(archive, destination, *, expected_sha256=None, max_files=MAX_FILES, max_bytes=MAX_BYTES):
    """Extract a ZIP or TAR.GZ of regular files as the new folder destination.

    Accepts archives from other tools too. The folder appears only after every
    member has passed the path, type, size and checksum guards.
    """
    _limits(max_files, max_bytes)
    destination = _new_destination(destination, directory=True)
    archive = _raw_path(archive, code='ARCHIVE_PATH', allow_trailing_sep=False)
    archive = _resolve_parent(archive, destination=False)
    _portable_archive_name(archive.name)
    safe_path(archive.parent, archive.name, exists=True)
    _require_staging_support()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _is_windows():
        from atomic_windows import pinned_directory as windows_pinned_directory
        try:
            with _Publication() as publication, windows_pinned_directory(destination.parent) as parent:
                with windows_private_stage(parent.path, prefix='.archive-',
                                           cleanup_max_depth=512,
                                           cleanup_max_entries=2 * max_files) as stage:
                    result = _read(archive, max_files, max_bytes, target=stage.path, expected=expected_sha256)
                    publication.publish_windows(result, stage, parent.path / destination.name)
        except RigError:
            raise
        except ValueError as exc:
            raise RigError('ARCHIVE_DESTINATION', str(exc), stage=STAGE) from exc
    else:
        with _Publication() as publication, pinned_directory_fd(destination.parent) as parent_fd:
            with private_stage_fd(parent_fd, prefix='.archive-') as stage_fd:
                primary = None
                try:
                    os.mkdir('payload', 0o777, dir_fd=stage_fd)
                    with _owned_fd(os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                           dir_fd=stage_fd)) as payload_fd:
                        payload_info = os.fstat(payload_fd)
                        result = _read(archive, max_files, max_bytes, target=payload_fd, expected=expected_sha256)
                        current = os.stat('payload', dir_fd=stage_fd, follow_symlinks=False)
                        require(stat.S_ISDIR(current.st_mode)
                                and (current.st_dev, current.st_ino) == (payload_info.st_dev, payload_info.st_ino),
                                'ARCHIVE_VERIFY', 'The staged extraction changed before publication.', stage=STAGE)
                        publication.rename(result, stage_fd, parent_fd, destination.name)
                except BaseException as exc:
                    primary = exc
                    raise
                finally:
                    if publication.receipt is None:
                        try:
                            _remove_tree_fd(stage_fd, 'payload')
                        except BaseException as cleanup_error:
                            if primary is None:
                                raise
                            if hasattr(primary, 'add_note'):
                                primary.add_note('Staged payload cleanup also failed: ' + str(cleanup_error))
    return result


def _redirect_failed_stdout():
    # CPython flushes its standard streams again at shutdown. Drain any
    # buffered receipt bytes into the null device instead of the failed sink.
    if sys.stdout is None or getattr(sys.stdout, 'closed', False):
        return
    descriptor = sys.stdout.fileno()
    sink = os.open(os.devnull, os.O_WRONLY)
    if sink != descriptor:
        try:
            os.dup2(sink, descriptor)
        finally:
            os.close(sink)


def main(argv=None, *, standalone=False):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('pack', help='Archive a folder; honors SOURCE_DATE_EPOCH.')
    command.add_argument('source', help='Folder to archive.')
    command.add_argument('destination', help='New .zip, .tar.gz or .tgz file outside the folder.')
    command = commands.add_parser('extract', help='Extract into a new folder after checking every member.')
    command.add_argument('archive', help='ZIP or TAR.GZ file.')
    command.add_argument('destination', help='New folder.')
    command.add_argument('--sha256', help='Refuse an archive with any other SHA-256.')
    args = parser.parse_args(argv)
    result = None
    try:
        result = (pack(args.source, args.destination) if args.command == 'pack' else
                  extract(args.archive, args.destination, expected_sha256=args.sha256))
    except RigError as exc:
        error = exc.report
    except ArchivePublicationCleanupError as exc:
        result = exc.receipt
        error = dict(code='ARCHIVE_IO', message=str(exc), cause=str(exc.__cause__))
    except OSError as exc:
        error = dict(code='ARCHIVE_IO', message=str(exc))
    else:
        try:
            if sys.stdout is None or getattr(sys.stdout, 'closed', False):
                raise OSError('Standard output is unavailable.')
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        except (OSError, ValueError) as exc:
            error = dict(code='ARCHIVE_IO', message=str(exc))
            if standalone:
                with suppress(OSError, ValueError):
                    _redirect_failed_stdout()
        else:
            return 0
    report = dict(ok=False, error=error)
    if result is not None:
        report.update(committed=True, receipt=result)
    print(json.dumps(report, indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(standalone=True))
