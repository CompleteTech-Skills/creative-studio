"""Transactional local LRU cache for reproducible build artifacts.

Keys are SHA-256 digests of an operation, its input digests, parameters and tool
version. Blobs are stored by content digest and one index names them, so replacing
the index is the only commit point for cache changes. Each transaction clears
abandoned cache staging files and unreferenced blobs. Standard library only.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tempfile
import time
import unicodedata

from atomic_publish import _rename_no_replace
from rig_errors import (MAX_JSON_BYTES, RigError, atomic_bytes, decode_json, finite_json, job_lock,
                        object_hash, portable_name, require)

VERSION = 1
KIND = 'studio-artifact-cache'
MAX_ENTRIES = 65536
MAX_INDEX_BYTES = MAX_JSON_BYTES
STAGE = 'artifact-cache'
# The first line is the standard signature that backup tools use to skip caches.
TAG_NAME = 'CACHEDIR.TAG'
TAG = (b'Signature: 8a477f597d28d172789f06886806bc55\n'
       b'# creative-studio artifact cache v1. Everything here is disposable.\n')
LOCK_NAME = '.cache.rig.lock'  # The sidecar that job_lock creates for root/cache.
_HASH = re.compile(r'[0-9a-f]{64}')
_OPERATION = re.compile(r'[a-z0-9][a-z0-9._-]{0,127}')
# Windows treats superscript digits as device numbers too.
_NUMBERED_DEVICE = re.compile(r'(?:com|lpt)[0-9¹²³] *(?:[.]|$)', re.IGNORECASE)
_RESOURCE_ERRORS = {errno.EMFILE, errno.ENFILE, errno.ENOMEM}


class _Damaged(OSError):
    """A source or blob cannot be read as the regular file it should be."""


def _reject_locations(value):
    # A location is not content: it differs between hosts, and its file can change
    # under an unchanged key. Its digest belongs in input_hashes instead.
    if isinstance(value, dict):
        for name, child in value.items():
            _reject_locations(name)
            _reject_locations(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_locations(child)
    elif isinstance(value, str):
        require(not (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
                     or value.lower().startswith('file:')),
                'CACHE_KEY', 'Key fields cannot be absolute paths; hash the file into input_hashes.', stage=STAGE)


def cache_key(operation, input_hashes, params, tool_version):
    """Return the canonical key of one build.

    input_hashes maps a portable role or relative name to the lowercase SHA-256 of
    that input, params is any finite JSON value, and tool_version names everything
    else that decides the output, such as tool and recipe versions.
    """
    require(isinstance(operation, str) and _OPERATION.fullmatch(operation) is not None,
            'CACHE_KEY', 'Operation must be a bounded lowercase identifier.', stage=STAGE)
    require(isinstance(tool_version, str) and len(tool_version) <= 1024 and bool(tool_version.strip()),
            'CACHE_KEY', 'Tool version must contain a non-whitespace character and be at most 1024 characters.',
            stage=STAGE)
    require(isinstance(input_hashes, dict), 'CACHE_KEY', 'Input hashes must map names to SHA-256 digests.', stage=STAGE)
    for name, digest in input_hashes.items():
        portable_name(name)
        require(isinstance(digest, str) and _HASH.fullmatch(digest) is not None,
                'CACHE_KEY', 'Each input needs a lowercase SHA-256 digest.', asset=name, stage=STAGE)
    finite_json(params)
    _reject_locations([params, tool_version])
    try:
        return object_hash(dict(schema_version=VERSION, kind=KIND + '-key', operation=operation,
                                input_hashes=input_hashes, params=params, tool_version=tool_version))
    except (TypeError, ValueError) as exc:
        raise RigError('CACHE_KEY', 'Parameters must be JSON values: ' + str(exc), stage=STAGE) from exc


def _check_key(key):
    require(isinstance(key, str) and _HASH.fullmatch(key) is not None, 'CACHE_KEY',
            'Use a key from cache_key().', stage=STAGE)


def _check_names(names):
    """Require portable relative names that can coexist in one directory everywhere."""
    files, folders = set(), {}
    for name in names:
        path = PurePosixPath(portable_name(name))
        require(len(name) <= 1024 and all(len(part.encode('utf-8')) <= 255 for part in path.parts),
                'CACHE_FILES', 'An artifact name is too long.', stage=STAGE)
        require(not any(_NUMBERED_DEVICE.match(part) for part in path.parts),
                'CACHE_FILES', 'Windows device names cannot be artifacts.', asset=name, stage=STAGE)
        alias = PurePosixPath(unicodedata.normalize('NFC', name).casefold())
        require(alias not in files, 'CACHE_FILES', 'Artifact names collide.', asset=name, stage=STAGE)
        files.add(alias)
        for parent, parent_alias in zip(path.parents, alias.parents):
            require(folders.setdefault(parent_alias, parent) == parent, 'CACHE_FILES',
                    'Artifact folder spellings collide.', asset=name, stage=STAGE)
    require(files.isdisjoint(folders), 'CACHE_FILES', 'An artifact name is also the folder of another.', stage=STAGE)


@contextmanager
def _regular_file(path):
    try:
        if path.is_symlink():
            raise OSError(errno.ELOOP, 'symbolic links are not artifacts')
        # O_NONBLOCK keeps a planted FIFO from hanging the open.
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
                     | getattr(os, 'O_NONBLOCK', 0))
    except OSError as exc:
        if exc.errno in _RESOURCE_ERRORS:
            raise
        raise _Damaged(exc.errno, str(exc)) from exc
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        os.close(fd)
        raise _Damaged(errno.EINVAL, 'not a regular file')
    with os.fdopen(fd, 'rb') as stream:
        yield stream, info


def _read(stream, size):
    try:
        return stream.read(size)
    except OSError as exc:
        if exc.errno in _RESOURCE_ERRORS or isinstance(exc, (BlockingIOError, InterruptedError)):
            raise
        raise _Damaged(exc.errno, str(exc)) from exc


def _copy(stream, target, limit):
    """Copy at most limit bytes and return the digest and size of what was written."""
    digest, size = hashlib.sha256(), 0
    with open(target, 'xb') as output:
        while True:
            block = _read(stream, 1024 * 1024)
            if not block:
                return digest.hexdigest(), size
            size += len(block)
            if size > limit:
                raise _Damaged(errno.EFBIG, 'file is larger than expected')
            digest.update(block)
            output.write(block)


def _discard(path):
    # Never fail a transaction over debris; the next one tries again.
    with suppress(OSError):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def _replace(staged, destination):
    if destination.is_dir() and not destination.is_symlink():
        _discard(destination)
    os.replace(staged, destination)


def _index_cost(entry):
    # At least the entry's encoded size, so entries within the budget always load again.
    return 160 + sum(128 + len(name.encode('utf-8')) for name in entry['files'])


def _encode(clock, entries):
    body = dict(schema_version=VERSION, kind=KIND, clock=clock, entries=entries)
    return json.dumps(dict(body, sha256=object_hash(body)), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')


def _decode(payload):
    """Return (clock, entries), or raise for an index this module did not write."""
    value = decode_json(payload, max_bytes=MAX_INDEX_BYTES)
    require(isinstance(value, dict) and set(value) == {'schema_version', 'kind', 'clock', 'entries', 'sha256'}
            and value.pop('sha256') == object_hash(value) and value['kind'] == KIND
            and type(value['schema_version']) is int and value['schema_version'] == VERSION
            and type(value['clock']) is int and isinstance(value['entries'], dict),
            'CACHE_INDEX', 'Malformed index.', stage=STAGE)
    used, sizes = set(), {}
    for key, entry in value['entries'].items():
        _check_key(key)
        require(isinstance(entry, dict) and set(entry) == {'used', 'files'} and type(entry['used']) is int
                and 0 < entry['used'] <= value['clock'] and entry['used'] not in used
                and isinstance(entry['files'], dict) and bool(entry['files']),
                'CACHE_INDEX', 'Malformed index entry.', stage=STAGE)
        used.add(entry['used'])
        _check_names(entry['files'])
        for record in entry['files'].values():
            require(isinstance(record, dict) and set(record) == {'sha256', 'bytes'}
                    and isinstance(record['sha256'], str) and _HASH.fullmatch(record['sha256']) is not None
                    and type(record['bytes']) is int and record['bytes'] >= 0
                    and sizes.setdefault(record['sha256'], record['bytes']) == record['bytes'],
                    'CACHE_INDEX', 'Malformed file record.', stage=STAGE)
    return value['clock'], value['entries']


class ArtifactCache:
    """One private cache directory shared by any number of local processes.

    max_bytes bounds the stored artifact bytes, counting identical files once. While
    put() runs, the files being added are also on disk. Limits belong to the instance
    and apply whenever it changes the cache.
    """

    def __init__(self, root, *, max_bytes, max_entries, lock_timeout=60.0):
        require(type(max_bytes) is int and max_bytes > 0, 'CACHE_LIMIT', 'max_bytes must be a positive integer.',
                stage=STAGE)
        require(type(max_entries) is int and 0 < max_entries <= MAX_ENTRIES, 'CACHE_LIMIT',
                f'max_entries must be between 1 and {MAX_ENTRIES}.', stage=STAGE)
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.lock_timeout = lock_timeout
        self._index = self.root / 'index.json'
        self._blobs = self.root / 'blobs'
        self._staging = self.root / 'staging'

    def fetch(self, key, destination):
        """Publish a cached artifact as the new directory destination.

        Returns its file records by name, or None on a miss. Every byte is hashed
        while it is copied, so a damaged entry is evicted and never published.
        """
        _check_key(key)
        destination = Path(os.path.abspath(destination))
        destination = destination.parent.resolve() / destination.name
        require(not os.path.lexists(destination) and not destination.is_relative_to(self.root), 'CACHE_DESTINATION',
                'Destination must be a new directory outside the cache.', asset=destination.name, stage=STAGE)
        with self._transaction():
            clock, entries = self._load()
            entry = entries.get(key)
            if entry is None:
                return None
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                    prefix='.artifact-', dir=destination.parent, ignore_cleanup_errors=True) as stage:
                payload = Path(stage) / 'payload'
                payload.mkdir()
                damaged = {record['sha256'] for name, record in entry['files'].items()
                           if not self._restore(record, payload / name)}
                if damaged:
                    # Other entries that share a damaged blob would miss as well.
                    self._commit(clock, {name: other for name, other in entries.items() if damaged.isdisjoint(
                        record['sha256'] for record in other['files'].values())})
                    return None
                entry['used'] = clock + 1
                self._commit(clock + 1, entries)
                _rename_no_replace(payload, destination)
            return entry['files']

    def put(self, key, files):
        """Store finished regular files, given as portable relative name to source path.

        Replaces the key's previous artifact and evicts the least recently used
        entries. Returns False, changing nothing, if this artifact alone exceeds the
        cache. Only contents are kept, not permissions or times.
        """
        _check_key(key)
        require(isinstance(files, dict) and bool(files), 'CACHE_FILES', 'An artifact needs named files.', stage=STAGE)
        _check_names(files)
        with self._transaction():
            clock, entries = self._load()
            if _index_cost(dict(files=files)) > MAX_INDEX_BYTES - 1024:
                return False
            records, staged, total = {}, {}, 0
            for name, source in sorted(files.items()):
                target = self._staging / str(len(records))
                with _regular_file(Path(source)) as (stream, before):
                    if before.st_size > self.max_bytes:
                        return False
                    digest, size = _copy(stream, target, self.max_bytes)
                    after = os.fstat(stream.fileno())
                require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                        and size == before.st_size, 'CACHE_SOURCE', 'Source changed while it was copied.',
                        asset=name, stage=STAGE)
                records[name] = dict(sha256=digest, bytes=size)
                if digest in staged:
                    target.unlink()
                    continue
                staged[digest] = target
                total += size
                if total > self.max_bytes:
                    return False
            for digest, target in staged.items():
                # Also repairs an existing copy that was damaged.
                _replace(target, self._blobs / digest)
            entries[key] = dict(used=clock + 1, files=records)
            self._commit(clock + 1, entries)
        return True

    def stats(self):
        """Return entry, file and unique byte counts from the index."""
        with self._transaction():
            entries = self._load()[1]
        sizes = {record['sha256']: record['bytes'] for entry in entries.values() for record in entry['files'].values()}
        return dict(entries=len(entries), files=sum(len(entry['files']) for entry in entries.values()),
                    bytes=sum(sizes.values()))

    def _restore(self, record, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with _regular_file(self._blobs / record['sha256']) as (stream, _):
                return _copy(stream, target, record['bytes']) == (record['sha256'], record['bytes'])
        except _Damaged:
            return False

    def _load(self):
        try:
            with _regular_file(self._index) as (stream, _):
                payload = _read(stream, MAX_INDEX_BYTES + 1)
            clock, entries = _decode(payload)
        except (_Damaged, RigError):
            # A transient read failure must not revive references after the sweep.
            # Invalidation errors propagate to _transaction before any blob is lost.
            if self._index.is_dir() and not self._index.is_symlink():
                self._index.rename(self._staging / 'damaged-index')
            else:
                self._index.unlink(missing_ok=True)
            clock, entries = 0, {}
        referenced = {record['sha256'] for entry in entries.values() for record in entry['files'].values()}
        self._sweep_blobs(referenced)
        return clock, entries

    def _commit(self, clock, entries):
        """Evict to the limits, publish the index, then delete unreferenced blobs."""
        uses, total = Counter(), 0
        for entry in entries.values():
            for record in entry['files'].values():
                total += 0 if uses[record['sha256']] else record['bytes']
                uses[record['sha256']] += 1
        cost = sum(map(_index_cost, entries.values()))
        for key in sorted(entries, key=lambda name: entries[name]['used']):
            if len(entries) <= self.max_entries and total <= self.max_bytes and cost <= MAX_INDEX_BYTES - 1024:
                break
            evicted = entries.pop(key)
            cost -= _index_cost(evicted)
            for record in evicted['files'].values():
                digest = record['sha256']
                uses[digest] -= 1
                if not uses[digest]:
                    total -= record['bytes']
                    del uses[digest]
        with tempfile.NamedTemporaryFile(mode='wb', dir=self._staging, delete=False) as stream:
            staged = Path(stream.name)
            stream.write(_encode(clock, entries))
            stream.flush()
            # Blobs need no flush: a torn blob costs one entry, a torn index all of them.
            os.fsync(stream.fileno())
        _replace(staged, self._index)
        self._sweep_blobs(uses)

    def _sweep_blobs(self, referenced):
        for name in os.listdir(self._blobs):
            if _HASH.fullmatch(name) and name not in referenced:
                _discard(self._blobs / name)

    @contextmanager
    def _transaction(self):
        try:
            self._check_root()
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            deadline = time.monotonic() + self.lock_timeout
            with ExitStack() as held:
                while True:
                    try:
                        held.enter_context(job_lock(self.root / 'cache'))
                        break
                    except RigError as exc:
                        if exc.report['code'] != 'RIG_BUSY':
                            raise
                        require(time.monotonic() < deadline, 'CACHE_BUSY', 'Another process is using the cache.',
                                retryable=True, stage=STAGE)
                    time.sleep(.02)
                if not self._check_root():
                    atomic_bytes(self.root / TAG_NAME, TAG)
                for path in (self._blobs, self._staging):
                    path.mkdir(mode=0o700, exist_ok=True)
                    require(not path.is_symlink(), 'CACHE_ROOT', 'Cache folders cannot be symbolic links.', stage=STAGE)
                self._clear_staging()
                try:
                    yield
                finally:
                    self._clear_staging()
        except OSError as exc:
            raise RigError('CACHE_IO', 'Cache transaction failed: ' + str(exc), stage=STAGE) from exc

    def _clear_staging(self):
        # Only the lock holder stages, so anything already here was abandoned.
        for name in os.listdir(self._staging):
            _discard(self._staging / name)

    def _check_root(self):
        """Return whether root is already a cache; refuse to adopt any other directory."""
        try:
            info = self.root.stat()
            # List before reading the tag, which another process may be creating.
            names = [name for name in os.listdir(self.root)
                     if name != LOCK_NAME and not name.startswith('.' + TAG_NAME + '-')]
        except FileNotFoundError:
            return False
        require(os.name == 'nt' or (info.st_uid == os.geteuid() and not info.st_mode & 0o022), 'CACHE_ROOT',
                'The cache directory must be yours and not writable by others.', stage=STAGE)
        try:
            with open(self.root / TAG_NAME, 'rb') as stream:
                tagged = stream.read(len(TAG) + 1) == TAG
        except FileNotFoundError:
            tagged = False
        require(tagged or not names, 'CACHE_ROOT', 'Choose an empty directory or an existing cache of this version.',
                stage=STAGE)
        return tagged
