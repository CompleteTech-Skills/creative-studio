"""Pack an explicit inventory into a reproducible ZIP or gzip-compressed TAR.

``pack(root, names, destination, format)`` accepts relative POSIX file names.
Components resembling generated DOS 8.3 aliases are excluded.
Only regular files are packed. Executable files get mode 0755, others 0644.
NFC names allow 1024 UTF-8 bytes overall and 255 per component. The configurable
limits apply to the number and total uncompressed bytes of members. Inputs
must remain unchanged during packing; this is not a hostile-filesystem sandbox.
"""

import datetime
import gzip
import os
from pathlib import Path
import re
import stat
import tarfile
import tempfile
import unicodedata
import zipfile

from portable_paths import existing_relative, is_windows_device_name


DEFAULT_MAX_MEMBERS = 10000
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024
_CHUNK = 1024 * 1024
# Entries mapped to zero by the HFS+ FastUnicodeCompare table (Apple TN1150).
_HFS_IGNORABLE = re.compile(r'[\u200c-\u200f\u202a-\u202e\u206a-\u206f\ufeff]')


def _epoch():
    value = os.environ.get('SOURCE_DATE_EPOCH')
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError('SOURCE_DATE_EPOCH must be a nonnegative integer')
    result = int(value)
    try:
        date = datetime.datetime.fromtimestamp(result, datetime.timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError('SOURCE_DATE_EPOCH is out of range') from exc
    if date.year > 2107:
        raise ValueError('SOURCE_DATE_EPOCH is out of range for ZIP')
    return result


def _looks_like_dos_alias(part):
    # Windows can assign a numeric suffix on extraction, even when the
    # source filesystem treats the short and long spellings as distinct.
    stem, _, extension = part.partition('.')
    return (len(stem) <= 8 and len(extension) <= 3 and '.' not in extension
            and re.search(r'~[0-9]+$', stem) is not None)


def _name_keys(part):
    # Folding can introduce combining marks even when the input is NFC.
    yield 'direct', unicodedata.normalize('NFD', part.casefold())
    hfs = _HFS_IGNORABLE.sub('', part)
    yield 'hfs', unicodedata.normalize('NFD', unicodedata.normalize('NFD', hfs).casefold())
    for form in ('NFC', 'NFD'):
        yield form, unicodedata.normalize('NFD', unicodedata.normalize(form, part).casefold())


def _inventory(root, names, max_members, max_bytes):
    if not isinstance(max_members, int) or not isinstance(max_bytes, int) or max_members < 0 or max_bytes < 0:
        raise ValueError('limits must be nonnegative integers')
    if root.is_symlink() or getattr(root, 'is_junction', lambda: False)() or not root.is_dir():
        raise ValueError('root must be a directory, not a link')
    entries, seen, components = [], set(), {}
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
        if any(is_windows_device_name(part) or _looks_like_dos_alias(part) for part in normalized):
            raise ValueError('member name is not portable')
        if name in seen:
            raise ValueError('duplicate or colliding member')
        seen.add(name)
        # Share one opaque ID across all keys for a component. Descendants
        # can then identify their parent without storing full path prefixes.
        parent = None
        for part in parts:
            node = (part, object())
            for key in _name_keys(part):
                node = components.setdefault((parent, key), node)
                if node[0] != part:
                    raise ValueError('colliding path components')
            parent = node[1]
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
        chunk = source.read(min(_CHUNK, remaining))
        if not chunk:
            raise ValueError('member changed while packing')
        destination.write(chunk)
        remaining -= len(chunk)
    if source.read(1):
        raise ValueError('member changed while packing')


def pack(root, names, destination, format, *, max_members=DEFAULT_MAX_MEMBERS, max_bytes=DEFAULT_MAX_BYTES):
    """Write a deterministic archive, replacing destination only on success."""
    if format not in ('zip', 'tar.gz'):
        raise ValueError('format must be zip or tar.gz')
    root, destination = Path(root), Path(destination)
    epoch = _epoch()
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
    date = datetime.datetime.fromtimestamp(zip_epoch, datetime.timezone.utc)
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
