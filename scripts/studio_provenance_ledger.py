"""Local, single-writer provenance lineage; validity is not review approval.

Paths are portable names relative to root. Each JSON line is an immutable
revision linked to its predecessor. Retain old source and output files at
separate paths when revisions must all remain verifiable. This local chain is
not signed and cannot detect removal of its final entries without an external
checkpoint. Review metadata is descriptive and never changes the review store.
"""
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from rig_errors import atomic_bytes, object_hash, open_payload, portable_name

MAX_ENTRY = 1024 * 1024
MAX_LEDGER = 32 * 1024 * 1024
MAX_ASSETS = 1024
ORIGINS = {'fixture', 'imported', 'generated'}
HEX = re.compile(r'^[0-9a-f]{64}$')
FIELDS = {'version', 'sequence', 'previous_sha256', 'request_sha256', 'seed',
          'references', 'transforms', 'outputs', 'review', 'entry_sha256'}


def _check_size(value):
    """Count compact ASCII JSON bytes before sorting, hashing or buffering."""
    remaining = MAX_ENTRY

    def charge(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise ValueError('entry exceeds size limit')

    def visit(item, depth):
        if isinstance(item, (dict, list, tuple)):
            if depth >= 64:
                raise ValueError('JSON nesting exceeds 64 levels')
            charge(2 + max(0, len(item) - 1))  # brackets and commas
            if isinstance(item, dict):
                for key, child in item.items():
                    if type(key) is not str:
                        raise ValueError('JSON keys must be plain strings')
                    visit(key, depth + 1)
                    charge(1)  # colon
                    visit(child, depth + 1)
            else:
                for child in item:
                    visit(child, depth + 1)
        elif isinstance(item, str):
            charge(2)  # quotes
            for start in range(0, len(item), 8192):
                chunk = item[start:start + 8192]
                if re.search(r'[\ud800-\udfff]', chunk):
                    raise ValueError('surrogate code point in JSON string')
                charge(len(json.encoder.encode_basestring_ascii(chunk)) - 2)
        else:
            if isinstance(item, int) and item.bit_length() > 4 * remaining:
                raise ValueError('entry exceeds size limit')
            try:
                charge(len(json.dumps(item, allow_nan=False)))
            except TypeError as exc:
                raise ValueError('invalid JSON value') from exc

    visit(value, 0)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('non-finite JSON number')


def _asset_digest(root, name, ledger_info=None):
    if not isinstance(name, str):
        raise ValueError('asset path must be a portable string')
    with open_payload(root, name) as (stream, info):
        if ledger_info is not None and os.path.samestat(info, ledger_info):
            raise ValueError('ledger cannot be an asset')
        digest = hashlib.sha256()
        remaining = info.st_size
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError('asset truncated while reading')
            digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1):
            raise ValueError('asset exceeds reported size')
    return digest.hexdigest()


def _descriptor(item, reference):
    keys = {'path', 'sha256', 'origin'} if reference else {'path', 'sha256'}
    if not isinstance(item, dict) or set(item) != keys:
        raise ValueError('invalid asset descriptor')
    if not isinstance(item['path'], str) or not item['path'] or len(item['path']) > 4096:
        raise ValueError('invalid asset path')
    portable_name(item['path'])
    if not isinstance(item['sha256'], str) or not HEX.fullmatch(item['sha256']):
        raise ValueError('invalid asset digest')
    if reference and (not isinstance(item['origin'], str) or item['origin'] not in ORIGINS):
        raise ValueError('invalid origin')


def _validate_fields(entry, index, previous):
    if not isinstance(entry, dict) or set(entry) != FIELDS:
        raise ValueError('incomplete ledger entry')
    if type(entry['version']) is not int or entry['version'] != 1 or type(entry['sequence']) is not int or entry['sequence'] != index:
        raise ValueError('invalid lineage sequence')
    if entry['previous_sha256'] != previous:
        raise ValueError('broken lineage link')
    for key in ('request_sha256', 'entry_sha256'):
        if not isinstance(entry[key], str) or not HEX.fullmatch(entry[key]):
            raise ValueError('invalid digest')
    if type(entry['seed']) is not int or not -(2**63) <= entry['seed'] < 2**63:
        raise ValueError('invalid seed')
    if not isinstance(entry['transforms'], dict) or (entry['review'] is not None and not isinstance(entry['review'], dict)):
        raise ValueError('invalid metadata')
    for key in ('references', 'outputs'):
        items = entry[key]
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_ASSETS:
            raise ValueError('asset list is empty or too large')
        for item in items:
            _descriptor(item, key == 'references')
        if len({item['path'] for item in items}) != len(items):
            raise ValueError('duplicate asset path')
    _check_size(entry)


def _validate(entry, index, previous):
    _validate_fields(entry, index, previous)
    payload = {key: value for key, value in entry.items() if key != 'entry_sha256'}
    if object_hash(payload) != entry['entry_sha256']:
        raise ValueError('entry digest mismatch')


def _decode_entry(line, index, previous):
    if len(line) > MAX_ENTRY:
        raise ValueError('entry exceeds size limit')
    entry = json.loads(line, parse_constant=_constant, object_pairs_hook=_pairs)
    _validate(entry, index, previous)
    return entry


def _read_history(ledger):
    try:
        def nonblocking(path, flags):
            return os.open(path, flags | getattr(os, 'O_NONBLOCK', 0))

        if not Path(ledger).is_file():
            raise ValueError('ledger is not a regular file')
        with open(ledger, 'rb', opener=nonblocking) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError('ledger is not a regular file')
            raw = stream.read(MAX_LEDGER + 1)
        if not raw or len(raw) > MAX_LEDGER or not raw.endswith(b'\n'):
            raise ValueError('empty, oversized or incomplete ledger')
        entries = []
        previous = None
        for line in raw.splitlines():
            entry = _decode_entry(line, len(entries) + 1, previous)
            entries.append(entry)
            previous = entry['entry_sha256']
        return entries, raw
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('cannot read ledger') from exc


def history(ledger):
    """Return validated entries in insertion order; malformed history raises ValueError."""
    return _read_history(ledger)[0]


def record(ledger, root, *, request, seed, references, transforms, outputs, review=None):
    """Append a bounded revision. Caller must serialize writers to this ledger."""
    ledger = Path(ledger)
    if ledger.is_symlink():
        raise ValueError('ledger cannot be a symbolic link')
    entries, raw = _read_history(ledger) if ledger.exists() else ([], b'')
    if not isinstance(request, dict) or not request or not isinstance(transforms, dict):
        raise ValueError('request and transforms must be objects')
    _check_size(request)
    request_digest = object_hash(request)
    if not isinstance(references, list) or not isinstance(outputs, list) or not 1 <= len(references) <= MAX_ASSETS or not 1 <= len(outputs) <= MAX_ASSETS:
        raise ValueError('references and outputs are required')
    ledger_info = ledger.stat() if entries else None
    refs = []
    for item in references:
        if not isinstance(item, dict) or set(item) != {'path', 'origin'} or not isinstance(item['origin'], str) or item['origin'] not in ORIGINS:
            raise ValueError('invalid reference')
        refs.append({'path': item['path'], 'origin': item['origin'], 'sha256': _asset_digest(root, item['path'], ledger_info)})
    derived = [{'path': name, 'sha256': _asset_digest(root, name, ledger_info)} for name in outputs]
    entry = {'version': 1, 'sequence': len(entries) + 1,
             'previous_sha256': entries[-1]['entry_sha256'] if entries else None,
             'request_sha256': request_digest, 'seed': seed, 'references': refs,
             'transforms': transforms, 'outputs': derived, 'review': review}
    # Reserve the exact space for the digest before hashing the payload.
    _validate_fields(dict(entry, entry_sha256='0' * 64), len(entries) + 1, entry['previous_sha256'])
    entry['entry_sha256'] = object_hash(entry)
    line = json.dumps(entry, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')
    # Check the exact bytes readers will see before replacing a valid ledger.
    revision = _decode_entry(line, len(entries) + 1, entry['previous_sha256'])
    if len(raw) + len(line) + 1 > MAX_LEDGER:
        raise ValueError('ledger exceeds size limit')
    atomic_bytes(ledger, raw + line + b'\n')
    return revision


def verify(ledger, root):
    """Rehash every recorded revision. VALID alone never grants approval."""
    try:
        entries = history(ledger)
    except ValueError as exc:
        return {'status': 'INVALID_RECORD', 'reason': str(exc)}
    changed = {'references': [], 'outputs': []}
    for entry in entries:
        for kind in changed:
            for asset in entry[kind]:
                try:
                    actual = _asset_digest(root, asset['path'])
                except (OSError, ValueError):
                    actual = None
                if actual != asset['sha256']:
                    changed[kind].append({'sequence': entry['sequence'], 'path': asset['path']})
    status = 'SOURCE_MODIFIED' if changed['references'] else 'STALE_ARTIFACT' if changed['outputs'] else 'VALID'
    return {'status': status, 'changed': changed}
