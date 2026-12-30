"""Bounded local jobs for trusted asset adapters; canonical stores own publication.

The journal contains data only. Adapters are installed Python code and must use
an idempotent token-aware publisher plus an authoritative recovery probe.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from types import MappingProxyType
from typing import Any, Protocol, TypedDict
import uuid

from portable_paths import existing_relative
from rig_errors import RigError, RoundedJsonInteger, atomic_json, decode_json, job_lock, object_hash, timestamp

RESOURCES = ('cpu', 'blender', 'preview', 'archive', 'io', 'hash', 'index')
DEFAULT_LIMITS = MappingProxyType(dict(
    cpu=2, blender=1, preview=1, archive=1, io=2, hash=2, index=1,
    runtime_seconds=300, attempts=3, jobs=4096, journal_bytes=1048576,
    stage_bytes=268435456, stage_files=4096,
))
ACTIVE = {'running', 'staged', 'verified', 'publishing'}
STATUSES = {'queued', 'interrupted', 'running', 'staged', 'verified', 'publishing',
            'published', 'failed', 'cancelled'}
_IDENTIFIER = re.compile(r'^[a-z0-9][a-z0-9_-]{0,95}$')
_ATOMIC_TEMP = re.compile(r'^\.([a-z0-9][a-z0-9_-]{0,95})\.json-[a-z0-9_]{8}\.tmp$')
MAX_ATOMIC_TEMPORARIES = 4096


class JobRecord(TypedDict):
    schema_version: int
    id: str
    kind: str
    sequence: int
    status: str
    parameters: dict
    parameters_sha256: str
    resources: list[str]
    estimates: dict
    limits: dict
    progress: float
    operation: str
    attempts: int
    created_at: str
    started_at: str | None
    finished_at: str | None
    history: list[dict]
    staged: dict | None
    verified: dict | None
    receipt: dict | None
    error: dict | None


class JobAdapter(Protocol):
    def stage(self, context: 'JobContext') -> dict: ...
    def verify(self, context: 'JobContext', staged: dict) -> dict: ...
    def publish(self, context: 'JobContext', staged: dict, verified: dict) -> dict: ...
    def recover(self, context: 'JobContext', staged: dict, verified: dict) -> dict: ...


def fail(code, message):
    raise RigError('ASSET_JOB_' + code, message)


def _number(value, minimum, maximum):
    return (type(value) in (int, float) and minimum <= value <= maximum
            and (type(value) is int or math.isfinite(value)))


def _saved_count(value, maximum):
    if not _number(value, 0, maximum) or int(value) != value:
        fail('CORRUPT', 'Job count must be an integer within the configured range.')
    return int(value)


def _valid_label(value):
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


def _valid_job_id(value):
    if not _valid_label(value):
        return False
    try:
        # The stricter device rule also excludes COM0 and LPT0.
        existing_relative(value, profile='scene3d')
    except ValueError:
        return False
    return True


def _identifier(value):
    if not _valid_job_id(value):
        fail('ID', 'Expected a bounded lowercase job identifier safe for portable filenames.')
    return value


def _limits(changes=None):
    if changes is not None and (not isinstance(changes, dict) or set(changes) - set(DEFAULT_LIMITS)):
        fail('LIMIT', 'Unknown job resource limit.')
    result = {**DEFAULT_LIMITS, **(changes or {})}
    for name, value in result.items():
        maximum = DEFAULT_LIMITS[name]
        if not _number(value, 1, maximum) or (name != 'runtime_seconds' and int(value) != value):
            fail('LIMIT', 'Limits must be positive finite values within the documented hard ceiling: ' + name)
        # Counts and read budgets must be integers even when JSON spells 1.0.
        if name != 'runtime_seconds': result[name] = int(value)
    return result


def _saved_limits(value):
    if type(value) is not dict or value.keys() != DEFAULT_LIMITS.keys():
        fail('CORRUPT', 'Saved limits must specify every resource ceiling.')
    return _limits(value)


def _diagnostic(exc):
    """Bound the whole report, including non-JSON and cyclic adapter details."""
    remaining = 64

    def clean(value, depth=0):
        nonlocal remaining
        remaining -= 1
        if depth > 5:
            return None
        if type(value) is str:
            # Discard the entire field, including spaced or quoted path components.
            value = value[:512]
            if '/' in value or '\\' in value:
                return '[redacted]'
            return value.encode('utf-8', 'replace').decode()
        if type(value) is dict:
            result = {}
            for key, child in value.items():
                if remaining < 2:
                    break
                name = clean(key if type(key) is str else '[key]', depth)
                result[name] = clean(child, depth + 1)
            return result
        if type(value) in (list, tuple):
            result = []
            for child in value:
                if remaining <= 0:
                    break
                result.append(clean(child, depth + 1))
            return result
        if type(value) is bool or _number(value, -2**53, 2**53):
            return value
        return None

    if isinstance(exc, RigError):
        return clean(exc.report)
    try:
        message = str(exc)
    except Exception:
        message = 'Adapter failed.'
    return dict(code='ASSET_JOB_ADAPTER', message=clean(message))


def _json(value, maximum=1048576, *, max_nodes=65536, persisted=False, snapshot=False):
    # Copy one container at a time so unvalidated requests stay within the
    # traversal budgets and never invoke arbitrary objects' deepcopy hooks.
    root = [value]
    pending, nodes = [(root, 0, 0)], 0
    while pending:
        parent, key, depth = pending.pop(); nodes += 1
        node = parent[key]
        if depth > 32 or nodes > max_nodes:
            fail('LIMIT', 'Job JSON exceeds its nesting or node budget.')
        if type(node) in (dict, list):
            if nodes + len(pending) + len(node) > max_nodes:
                fail('LIMIT', 'Job JSON exceeds its node budget.')
            if snapshot:
                parent[key] = node = node.copy()
        if type(node) is dict:
            if len(node) > 4096 or any(type(k) is not str or len(k) > 1024 for k in node):
                fail('JSON', 'Job JSON object keys must be bounded strings.')
            pending.extend((node, k, depth + 1) for k in node)
        elif type(node) is list:
            if len(node) > 65536: fail('LIMIT', 'Job JSON array is too large.')
            pending.extend((node, i, depth + 1) for i in range(len(node)))
        elif type(node) is str:
            if len(node) > maximum: fail('LIMIT', 'Job JSON string is too large.')
        elif node is not None and type(node) not in (int, float, bool):
            fail('JSON', 'Job data must contain JSON values only.')
    value = root[0]
    # Match atomic_json's indentation and trailing newline for persisted records.
    encoder = json.JSONEncoder(indent=2 if persisted else None, ensure_ascii=False, allow_nan=False)
    size = 1 if persisted else 0
    try:
        for chunk in encoder.iterencode(value):
            size += len(chunk.encode('utf-8'))
            if size > maximum:
                break
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise RigError('ASSET_JOB_JSON', 'Job data must be bounded finite JSON.') from exc
    if size > maximum:
        fail('LIMIT', 'Job JSON exceeds its byte budget.')
    return value


def _plain_floats(value):
    """Drop decoder rounding markers from arbitrary JSON payload trees."""
    pending = [value]
    while pending:
        node = pending.pop()
        if type(node) is dict:
            for key, child in node.items():
                if isinstance(child, RoundedJsonInteger):
                    node[key] = float(child)
                elif type(child) in (dict, list):
                    pending.append(child)
        elif type(node) is list:
            for index, child in enumerate(node):
                if isinstance(child, RoundedJsonInteger):
                    node[index] = float(child)
                elif type(child) in (dict, list):
                    pending.append(child)


def _safe_tree(path):
    """The private journal uses canonical paths, never links or special files."""
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.exists() or parent.is_symlink():
            info = parent.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                fail('PATH', 'Job paths cannot contain symlinks or reparse points.')
    return path


def _private_dir(path, *, missing_code='CORRUPT', missing_message='Job store directory is missing.'):
    path = _safe_tree(path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        fail(missing_code, missing_message)
    if not stat.S_ISDIR(info.st_mode):
        fail(missing_code, missing_message)
    if os.name != 'nt' and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        fail('PATH', 'Job store directories must be owned by this user with mode 0700.')
    return info


@contextmanager
def _lock(root):
    try:
        with job_lock(_safe_tree(root)):
            yield
    except RigError as exc:
        if exc.report['code'] == 'RIG_BUSY':
            fail('BUSY', 'Another cooperating job writer or worker owns this operation; retry later.')
        raise


@contextmanager
def _worker_lock(root):
    # Retry acquisition only. Never repeat a write or a failed unlock.
    deadline = time.monotonic() + 5
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_lock(root))
                break
            except RigError as exc:
                if exc.report['code'] != 'ASSET_JOB_BUSY' or time.monotonic() >= deadline:
                    raise
                time.sleep(.01)
        yield


@dataclass
class JobContext:
    manager: 'JobManager'
    id: str
    deadline: float
    started_at: str | None = None
    attempt: int | None = None

    def __post_init__(self):
        _identifier(self.id)

    @property
    def token(self) -> str:
        return _identifier(self.id)

    @property
    def stage_dir(self) -> Path:
        path = _safe_tree(self.manager.root / 'staging' / _identifier(self.id))
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return path

    @property
    def parameters(self) -> dict:
        return deepcopy(self.manager._read(self.id)['parameters'])

    @property
    def limits(self) -> dict:
        return deepcopy(self.manager._read(self.id)['limits'])

    def check_cancelled(self) -> None:
        if time.monotonic() >= self.deadline:
            fail('TIMEOUT', 'Job runtime budget exhausted; staged evidence is retained.')
        if self.manager._cancel_path(self.id).exists():
            fail('CANCELLED', 'Job was cancelled; unpromoted staged evidence is retained.')
        self.manager._inventory(self.id, hash_contents=False)

    def progress(self, fraction: float, operation: str) -> None:
        self.check_cancelled()
        if not _number(fraction, 0, 1) or not isinstance(operation, str) or len(operation) > 256:
            fail('PROGRESS', 'Progress must be finite in [0,1] with a bounded operation label.')
        with _worker_lock(self.manager.root / 'journal'):
            record = self.manager._read(self.id)
            if (not self.started_at or record['started_at'] != self.started_at
                    or record['attempts'] != self.attempt or record['status'] not in ACTIVE):
                fail('PROGRESS', 'Progress belongs to an inactive worker.')
            if self.manager._cancel_path(self.id).exists():
                fail('CANCELLED', 'Job was cancelled.')
            record['progress'] = float(fraction)
            record['operation'] = operation
            self.manager._write(record)


class JobManager:
    def __init__(self, root: str | Path, *, limits: dict | None = None, create: bool = False):
        self.root = _safe_tree(root)
        requested_limits = _limits(limits)
        if create:
            if self.root.exists() and not self.root.is_dir():
                fail('PATH', 'Job store root must be a directory.')
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private_dir(self.root, missing_code='MISSING',
                     missing_message='Job store does not exist; explicitly create it first.')
        for name in ('records', 'staging', 'leases', 'slots', 'cancel'):
            child = _safe_tree(self.root / name)
            if create:
                if child.exists() and not child.is_dir():
                    fail('CORRUPT', 'Job store is missing an owned directory: ' + name)
                child.mkdir(mode=0o700, exist_ok=True)
            _private_dir(child, missing_code='CORRUPT',
                         missing_message='Job store is missing an owned directory: ' + name)
        with _lock(self.root / 'journal'):
            config = _safe_tree(self.root / 'config.json')
            if not config.exists():
                if not create:
                    fail('CORRUPT', 'Job store has no durable resource configuration.')
                atomic_json(config, {'schema_version': 1, 'limits': requested_limits})
            try:
                if not config.is_file() or config.stat().st_nlink != 1 or config.stat().st_size > 4096:
                    fail('CORRUPT', 'Invalid job resource configuration file.')
                saved = decode_json(config.read_bytes(), max_bytes=4096, mark_rounded_integers=True)
                if (type(saved) is not dict or set(saved) != {'schema_version', 'limits'}
                        or type(saved['schema_version']) is not int or saved['schema_version'] != 1):
                    fail('CORRUPT', 'Invalid job resource configuration contract.')
                actual = _saved_limits(saved['limits'])
            except (OSError, ValueError, TypeError) as exc:
                raise RigError('ASSET_JOB_CORRUPT', 'Cannot read job resource configuration.') from exc
            if limits is not None and requested_limits != actual:
                fail('LIMIT', 'Resource configuration is immutable; reopen with the stored limits.')
            self._limits = MappingProxyType(actual)

    @property
    def limits(self) -> dict:
        """Return a copy of the durable store limits."""
        return self._limits.copy()

    def _path(self, identifier):
        return _safe_tree(self.root / 'records' / (_identifier(identifier) + '.json'))

    def _cancel_path(self, identifier):
        return _safe_tree(self.root / 'cancel' / (_identifier(identifier) + '.json'))

    def _read(self, identifier) -> JobRecord:
        path = self._path(identifier)
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > self._limits['journal_bytes']:
                fail('CORRUPT', 'Job record is not a bounded owned regular file.')
            with path.open('rb') as source:
                data = source.read(self._limits['journal_bytes'] + 1)
            record = decode_json(data, max_bytes=self._limits['journal_bytes'], mark_rounded_integers=True)
        except (OSError, ValueError, RecursionError) as exc:
            raise RigError('ASSET_JOB_RECORD', 'Cannot load the requested job record.') from exc
        required = set(JobRecord.__annotations__)
        try:
            valid = not (not isinstance(record, dict) or set(record) != required
            or type(record['schema_version']) is not int or record['schema_version'] != 1
            or record['id'] != identifier or record['status'] not in STATUSES
            or not isinstance(record['parameters'], dict) or object_hash(record['parameters']) != record['parameters_sha256']
            or not isinstance(record['resources'], list) or not record['resources']
            or len(set(record['resources'])) != len(record['resources']) or set(record['resources']) - set(RESOURCES)
            or not isinstance(record['history'], list) or len(record['history']) > 100
            or not _number(record['progress'], 0, 1)
            or not _valid_label(record['kind'])
            or not isinstance(record['estimates'], dict)
            or not isinstance(record['operation'], str) or len(record['operation']) > 256
            or any(record[k] is not None and not isinstance(record[k], dict) for k in ('staged', 'verified', 'receipt', 'error'))
            or any(record[k] is not None and not isinstance(record[k], str) for k in ('started_at', 'finished_at'))
            or not isinstance(record['created_at'], str)
            or (record['status'] == 'staged' and record['staged'] is None)
            or (record['verified'] is not None and record['staged'] is None)
            or (record['status'] in ('verified', 'publishing', 'published') and record['verified'] is None)
            or (record['status'] == 'published') != (record['receipt'] is not None)
            or (record['staged'] is not None and (set(record['staged']) != {'data', 'inventory'}
                or not isinstance(record['staged']['data'], dict) or not isinstance(record['staged']['inventory'], list)))
            )
        except (ValueError, TypeError, KeyError, RecursionError):
            valid = False
        if not valid:
            fail('CORRUPT', 'Job journal identity, parameters, state or resource contract is invalid.')
        record['attempts'] = _saved_count(record['attempts'], self._limits['attempts'])
        record['sequence'] = _saved_count(record['sequence'], self._limits['jobs'] - 1)
        record['limits'] = _saved_limits(record['limits'])
        if record['limits'] != self._limits:
            fail('CORRUPT', 'Job limits differ from the durable store configuration.')
        for field in ('parameters', 'verified', 'receipt', 'error'):
            if record[field] is not None:
                _plain_floats(record[field])
        if record['staged'] is not None:
            _plain_floats(record['staged']['data'])
        _json(record, self._limits['journal_bytes'])
        return record

    def _admit(self, record, *, reserve_receipt=False):
        limit = self._limits['journal_bytes']
        # Each extra JSON node requires at least one byte in the indented receipt.
        reserve = min(16384, limit // 4) if reserve_receipt else 0
        _json(record, limit - reserve, max_nodes=65536 - reserve, persisted=True)

    def _write(self, record):
        if record['status'] in ACTIVE | {'queued'}:
            # A checkpoint must leave room to start, interrupt, cancel or fail.
            minimum = dict(record, history=[], operation='resume-requested',
                           started_at='0' * 32, finished_at=timestamp(), status='interrupted',
                           error=dict(code='ASSET_JOB_ADAPTER'))
            self._admit(minimum)
            if record['status'] in ('verified', 'publishing'):
                self._admit(dict(minimum, error=None), reserve_receipt=True)

        while True:
            try:
                self._admit(record)
                break
            except RigError as exc:
                if exc.report['code'] != 'ASSET_JOB_LIMIT':
                    raise
                if record['history']:
                    record['history'] = record['history'][len(record['history']) // 2 + 1:]
                elif record['error']:
                    code = record['error'].get('code')
                    record['error'] = dict(code=code) if len(record['error']) > 1 else None
                else:
                    raise
        path = self._path(record['id'])
        # Windows readers can briefly deny replacement of an open file.
        deadline = time.monotonic() + 2
        while True:
            try:
                atomic_json(path, record)
                return
            except PermissionError:
                if os.name != 'nt' or time.monotonic() >= deadline:
                    raise
                time.sleep(.01)

    @staticmethod
    def _stamp(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_ctime_ns, info.st_mode, info.st_nlink)

    def _snapshot(self):
        """Speculate outside the lock. Only the second scan decides membership."""
        known = {}
        with os.scandir(_safe_tree(self.root / 'records')) as paths:
            for index, entry in enumerate(paths):
                if (len(known) >= self._limits['jobs']
                        or index >= self._limits['jobs'] + MAX_ATOMIC_TEMPORARIES):
                    break
                path = Path(entry.path)
                if path.suffix == '.json' and _valid_job_id(path.stem):
                    try:
                        stamp = self._stamp(path.lstat())
                        if stamp[1]:
                            known[path.stem] = stamp, self._read(path.stem)
                    except (RigError, OSError):
                        # A concurrent replace may have invalidated the read.
                        continue
        return known

    def _records(self, known):
        """Revalidate atomic replacements, new records and temporaries under lock."""
        result, entries, temporaries = [], 0, 0
        # Bound enumeration before materializing/sorting any directory inventory.
        with os.scandir(_safe_tree(self.root / 'records')) as paths:
            for entry in paths:
                entries += 1
                if entries > self._limits['jobs'] + MAX_ATOMIC_TEMPORARIES:
                    fail('LIMIT', 'Job store exceeds its directory entry ceiling.')
                path = Path(entry.path)
                temporary = _ATOMIC_TEMP.fullmatch(path.name)
                if temporary and _valid_job_id(temporary.group(1)):
                    info = _safe_tree(path).lstat()
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or info.st_size > self._limits['journal_bytes']
                        or (os.name != 'nt' and (info.st_uid != os.geteuid() or info.st_mode & 0o077))):
                        fail('CORRUPT', 'Atomic journal temporary is not a bounded private regular file.')
                    temporaries += 1
                    if temporaries > MAX_ATOMIC_TEMPORARIES:
                        fail('LIMIT', 'Too many retained atomic journal temporaries.')
                    # Leave exact bytes for diagnosis; never infer publication.
                    continue
                if path.suffix != '.json' or not _valid_job_id(path.stem):
                    fail('CORRUPT', 'Unexpected file in the job record inventory.')
                if len(result) >= self._limits['jobs']:
                    fail('LIMIT', 'Job store exceeds its record ceiling.')
                cached = known.get(path.stem)
                if cached and cached[0] == self._stamp(path.lstat()):
                    result.append(cached[1])
                else:
                    result.append(self._read(path.stem))
        return sorted(result, key=lambda value: (value['sequence'], value['id']))

    def submit(self, kind: str, parameters: dict, *, resources=('io',), estimates=None,
               key: str | None = None) -> JobRecord:
        if not _valid_label(kind):
            fail('ID', 'Expected a bounded lowercase job kind.')
        if not isinstance(parameters, dict):
            fail('PARAMETERS', 'Job parameters must be an explicit JSON object.')
        if not isinstance(resources, (tuple, list)):
            fail('RESOURCE', 'Choose unique supported resource pools.')
        resources = list(resources)
        if (not resources or any(type(r) is not str for r in resources)
            or set(resources) - set(RESOURCES) or len(set(resources)) != len(resources)):
            fail('RESOURCE', 'Choose unique supported resource pools.')
        if estimates is not None and not isinstance(estimates, dict):
            fail('ESTIMATE', 'Resource estimates must contain finite nonnegative measurements.')
        estimates = {} if estimates is None else dict.copy(estimates)
        if any(not isinstance(k, str) or not _number(v, 0, 2**53) for k, v in estimates.items()):
            fail('ESTIMATE', 'Resource estimates must contain finite nonnegative measurements.')
        parameters = _json(parameters, self._limits['journal_bytes'] // 4, snapshot=True)
        digest = object_hash(parameters)
        identifier = _identifier(key) if key is not None else uuid.uuid4().hex
        known = self._snapshot()
        with _lock(self.root / 'journal'):
            records = self._records(known)
            if self._path(identifier).exists():
                record = self._read(identifier)
                if (record['kind'], record['parameters_sha256'], record['resources'], record['estimates']) != (kind, digest, resources, estimates):
                    fail('CONFLICT', 'Idempotency key already names a different request.')
                return deepcopy(record)
            sequence = records[-1]['sequence'] + 1 if records else 0
            if len(records) >= self._limits['jobs'] or sequence >= self._limits['jobs']:
                fail('LIMIT', 'Job record budget is exhausted.')
            record = JobRecord(schema_version=1, id=identifier, kind=kind,
                sequence=sequence,
                status='queued', parameters=parameters, parameters_sha256=digest,
                resources=resources, estimates=estimates, limits=self._limits.copy(),
                progress=0., operation='queued', attempts=0, created_at=timestamp(), started_at=None,
                finished_at=None, history=[], staged=None, verified=None, receipt=None, error=None)
            self._write(record)
            return deepcopy(record)

    def list(self) -> list[JobRecord]:
        known = self._snapshot()
        with _lock(self.root / 'journal'):
            records = self._records(known)
        queued = [r for r in records if r['status'] == 'queued' and not self._cancel_path(r['id']).exists()]
        positions = {r['id']: i for i, r in enumerate(queued, 1)}
        return [dict(r, queue_position=positions.get(r['id'])) for r in records]

    def _save_cancelled(self, record):
        record.update(status='cancelled', operation='cancelled', finished_at=timestamp())
        self._write(record)

    def status(self, identifier: str) -> JobRecord:
        _identifier(identifier)
        record = self._read(identifier)
        if record['status'] in ACTIVE or (record['status'] == 'queued' and self._cancel_path(identifier).exists()):
            try:
                with _lock(self.root / 'leases' / identifier):
                    with _lock(self.root / 'journal'):
                        record = self._read(identifier)
                        if record['status'] in ACTIVE | {'queued'} and self._cancel_path(identifier).exists():
                            self._save_cancelled(record)
                        elif record['status'] in ACTIVE:
                            record.update(status='interrupted', operation='worker-exited')
                            self._write(record)
            except RigError as exc:
                if exc.report['code'] != 'ASSET_JOB_BUSY':
                    raise
        return deepcopy(record)

    def cancel(self, identifier: str) -> JobRecord:
        _identifier(identifier)
        with _lock(self.root / 'journal'):
            record = self._read(identifier)
            if record['status'] == 'published':
                fail('PUBLISHED', 'Published output cannot be cancelled; use its canonical lifecycle API.')
            if record['verified'] is not None:
                fail('RECOVERY', 'Publication state must be resolved before cancellation.')
            if record['status'] in ACTIVE:
                atomic_json(self._cancel_path(identifier), {'id': identifier, 'at': timestamp()})
            else:
                self._save_cancelled(record)
            return deepcopy(record)

    def resume(self, identifier: str) -> JobRecord:
        _identifier(identifier)
        with _lock(self.root / 'leases' / identifier):
            with _lock(self.root / 'journal'):
                record = self._read(identifier)
                if record['status'] == 'published':
                    return deepcopy(record)
                if record['attempts'] >= record['limits']['attempts'] and (record['staged'] is None or record['verified'] is None):
                    fail('ATTEMPTS', 'Job retry ceiling exhausted; submit a corrected request with a new key.')
                marker = self._cancel_path(identifier)
                if record['status'] in ACTIVE | {'queued'} and marker.exists():
                    # An exit after unlink must still leave the accepted cancellation durable.
                    self._save_cancelled(record)
                marker.unlink(missing_ok=True)
                record['status'] = 'queued'
                record['operation'] = 'resume-requested'
                record['error'] = None
                self._write(record)
                return deepcopy(record)

    def _inventory(self, identifier, *, hash_contents=True):
        _identifier(identifier)
        stage = _safe_tree(self.root / 'staging' / identifier)
        try:
            stage.lstat()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise RigError('ASSET_JOB_PATH', 'Cannot inspect staging root.') from exc
        limits = self._read(identifier)['limits']
        inventory, count, size = [], 0, 0
        def scan_error(exc):
            raise RigError('ASSET_JOB_PATH', 'Cannot scan staging directory.') from exc

        for base, dirs, files in os.walk(stage, followlinks=False, onerror=scan_error):
            for name in dirs + files:
                try:
                    name.encode('utf-8')
                except UnicodeError as exc:
                    raise RigError('ASSET_JOB_PATH', 'Staging names must be UTF-8.') from exc
            for name in dirs:
                path = _safe_tree(Path(base) / name)
                if not path.is_dir(): fail('PATH', 'Invalid staging directory.')
            for name in files:
                path = _safe_tree(Path(base) / name)
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    fail('PATH', 'Staged output must be a single owned regular file.')
                count += 1; size += info.st_size
                if count > limits['stage_files'] or size > limits['stage_bytes']:
                    fail('LIMIT', 'Staged output exceeds its file or byte budget.')
                digest = hashlib.sha256()
                if hash_contents:
                    with path.open('rb') as source:
                        for block in iter(lambda: source.read(1024 * 1024), b''):
                            digest.update(block)
                inventory.append(dict(path=path.relative_to(stage).as_posix(), bytes=info.st_size, sha256=digest.hexdigest() if hash_contents else None))
        return sorted(inventory, key=lambda r: r['path'])

    def _transition(self, identifier, state, *, release=None, **changes):
        _identifier(identifier)
        with _worker_lock(self.root / 'journal'):
            record = self._read(identifier)
            if record['status'] == 'published':
                return record
            if self._cancel_path(identifier).exists():
                if state not in ('failed', 'cancelled'):
                    fail('CANCELLED', 'Job was cancelled before publication.')
                state = 'cancelled'
                changes['error'] = dict(code='ASSET_JOB_CANCELLED', message='Job was cancelled.')
            record.update(status=state, operation=state, **deepcopy(changes))
            record['history'] = [*record['history'], dict(status=state, at=timestamp(), attempt=record['attempts'])][-100:]
            self._write(record)
            if release is not None:
                release()
            return record

    def run(self, identifier: str, adapter: JobAdapter) -> JobRecord:
        """Run synchronously in a worker process; different processes share OS slots.

        Adapters must check context cancellation during bounded expensive loops.
        Subprocesses must independently enforce the same deadline/resource limits.
        """
        _identifier(identifier)
        known = self._snapshot()
        with ExitStack() as slots:
            slots.enter_context(_lock(self.root / 'leases' / identifier))
            with _lock(self.root / 'journal'):
                record = self._read(identifier)
                if record['status'] == 'published': return deepcopy(record)
                if record['status'] == 'queued' and self._cancel_path(identifier).exists():
                    self._save_cancelled(record)
                if record['status'] == 'cancelled': fail('CANCELLED', 'Explicitly resume this cancelled job before running.')
                if record['status'] != 'queued':
                    fail('RESUME', 'Explicitly resume a failed or interrupted job before retrying.')
                pools = set(record['resources'])
                earlier = any(r['sequence'] < record['sequence'] and r['status'] == 'queued'
                              and pools.intersection(r['resources'])
                              and not self._cancel_path(r['id']).exists()
                              for r in self._records(known))
                del known
                if earlier: fail('QUEUED', 'An earlier queued job owns priority in a requested resource pool.')
                for resource in sorted(record['resources']):
                    acquired = False
                    for index in range(record['limits'][resource]):
                        try:
                            slots.enter_context(_lock(self.root / 'slots' / (resource + '-' + str(index))))
                            acquired = True; break
                        except RigError as exc:
                            if exc.report['code'] != 'ASSET_JOB_BUSY': raise
                    if not acquired: fail('BUSY', 'Requested worker pool is at capacity: ' + resource)
                recovery_only = record['attempts'] >= record['limits']['attempts']
                if recovery_only and (record['staged'] is None or record['verified'] is None):
                    fail('ATTEMPTS', 'Job retry ceiling exhausted.')
                # Probes at the ceiling share an attempt number, so bind callbacks
                # to the precise start time as well.
                record.update(status='running', attempts=record['attempts'] + (not recovery_only),
                              started_at=datetime.now(timezone.utc).isoformat(timespec='microseconds'),
                              operation='running', finished_at=None, error=None)
                record['history'] = [*record['history'], dict(status='running', at=record['started_at'], attempt=record['attempts'])][-100:]
                self._write(record)
            context = JobContext(self, identifier, time.monotonic() + record['limits']['runtime_seconds'],
                                 record['started_at'], record['attempts'])
            try:
                context.check_cancelled()
                staged = record['staged']
                if staged is None:
                    data = adapter.stage(context)
                    if not isinstance(data, dict): fail('ADAPTER', 'Stage must return a JSON object.')
                    staged = dict(data=data, inventory=self._inventory(identifier))
                    staged = self._transition(identifier, 'staged', staged=staged)['staged']
                elif staged['inventory'] != self._inventory(identifier):
                    fail('CHANGED', 'Retained staging inventory changed; do not replay or publish this job.')
                context.check_cancelled()
                verified = record['verified']
                if verified is None:
                    verified = adapter.verify(context, deepcopy(staged['data']))
                    if not isinstance(verified, dict): fail('ADAPTER', 'Verification must return a JSON object.')
                    if staged['inventory'] != self._inventory(identifier):
                        fail('CHANGED', 'Staged output changed during verification; result discarded.')
                    verified = self._transition(identifier, 'verified', verified=verified)['verified']
                if staged['inventory'] != self._inventory(identifier):
                    fail('CHANGED', 'Verification changed staged output; publication is refused.')
                context.check_cancelled()
                # Recovery always probes the canonical publisher before publication,
                # including after an exit between publication and receipt journaling.
                recovered = adapter.recover(context, deepcopy(staged['data']), deepcopy(verified))
                if not isinstance(recovered, dict) or recovered.get('status') not in ('published', 'unpublished'):
                    fail('RECOVERY', 'Publisher could not establish authoritative publication state.')
                if recovery_only and recovered['status'] != 'published':
                    fail('ATTEMPTS', 'Job retry ceiling exhausted; no further publication is permitted.')
                context.check_cancelled()
                if recovered['status'] == 'published':
                    receipt = recovered.get('receipt')
                else:
                    if staged['inventory'] != self._inventory(identifier):
                        fail('CHANGED', 'Recovery changed staged output; publication is refused.')
                    self._transition(identifier, 'publishing')
                    context.check_cancelled()
                    receipt = adapter.publish(context, deepcopy(staged['data']), deepcopy(verified))
                if not isinstance(receipt, dict):
                    fail('ADAPTER', 'Publisher must return its exact JSON receipt.')
                return self._transition(identifier, 'published', receipt=receipt, progress=1.,
                                        finished_at=timestamp(), release=slots.close)
            except Exception as exc:
                error = _diagnostic(exc)
                state = 'cancelled' if error.get('code') == 'ASSET_JOB_CANCELLED' else 'failed'
                final = self._transition(identifier, state, error=error, finished_at=timestamp(),
                                         release=slots.close)
                if final['status'] == 'published':
                    return final
                if final['status'] == 'cancelled' and state != 'cancelled':
                    fail('CANCELLED', 'Job was cancelled before publication.')
                if isinstance(exc, RigError): raise
                raise RigError('ASSET_JOB_ADAPTER', 'Trusted adapter failed; staged evidence retained.') from exc
