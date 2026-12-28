"""Local, single-writer provenance lineage; validity is not review approval.

Paths are portable names relative to root. Each JSON line is an immutable
revision linked to its predecessor. Retain old source and output files at
separate paths when revisions must all remain verifiable. This local chain is
not signed and cannot detect removal of its final entries without an external
checkpoint. Review metadata is descriptive and never changes the review store.
"""
import json
import re
from pathlib import Path

from rig_errors import atomic_bytes, finite_json, object_hash, portable_name, safe_path, sha256

MAX_ENTRY = 1024 * 1024
MAX_LEDGER = 32 * 1024 * 1024
MAX_ASSETS = 1024
ORIGINS = {'fixture', 'imported', 'generated'}
HEX = re.compile(r'^[0-9a-f]{64}$')
FIELDS = {'version', 'sequence', 'previous_sha256', 'request_sha256', 'seed',
          'references', 'transforms', 'outputs', 'review', 'entry_sha256'}


def _json(value):
    finite_json(value, strict_container_depth=True)
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if any('\ud800' <= char <= '\udfff' for char in item):
                raise ValueError('surrogate code point in JSON string')
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    try:
        data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError('invalid JSON value') from exc
    if len(data) > MAX_ENTRY:
        raise ValueError('entry exceeds size limit')
    return data


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('non-finite JSON number')


def _path(root, name):
    # safe_path rejects escapes and symlinks, including dangling links.
    if not isinstance(name, str):
        raise ValueError('asset path must be a portable string')
    path = safe_path(root, name, exists=True)
    if not path.is_file():
        raise ValueError('asset is not a regular file')
    return path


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


def _validate(entry, index, previous):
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
    _json(entry)
    payload = {key: value for key, value in entry.items() if key != 'entry_sha256'}
    if object_hash(payload) != entry['entry_sha256']:
        raise ValueError('entry digest mismatch')


def _read_history(ledger):
    try:
        with Path(ledger).open('rb') as stream:
            raw = stream.read(MAX_LEDGER + 1)
        if not raw or len(raw) > MAX_LEDGER or not raw.endswith(b'\n'):
            raise ValueError('empty, oversized or incomplete ledger')
        entries = []
        previous = None
        for line in raw.splitlines():
            if len(line) > MAX_ENTRY:
                raise ValueError('entry exceeds size limit')
            entry = json.loads(line, parse_constant=_constant, object_pairs_hook=_pairs)
            _validate(entry, len(entries) + 1, previous)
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
    _json(request)
    if not isinstance(references, list) or not isinstance(outputs, list) or not 1 <= len(references) <= MAX_ASSETS or not 1 <= len(outputs) <= MAX_ASSETS:
        raise ValueError('references and outputs are required')
    def asset_path(name):
        path = _path(root, name)
        if ledger.exists() and path.samefile(ledger):
            raise ValueError('ledger cannot be an asset')
        return path

    refs = []
    for item in references:
        if not isinstance(item, dict) or set(item) != {'path', 'origin'} or not isinstance(item['origin'], str) or item['origin'] not in ORIGINS:
            raise ValueError('invalid reference')
        refs.append({'path': item['path'], 'origin': item['origin'], 'sha256': sha256(asset_path(item['path']))})
    derived = [{'path': name, 'sha256': sha256(asset_path(name))} for name in outputs]
    entry = {'version': 1, 'sequence': len(entries) + 1,
             'previous_sha256': entries[-1]['entry_sha256'] if entries else None,
             'request_sha256': object_hash(request), 'seed': seed, 'references': refs,
             'transforms': transforms, 'outputs': derived, 'review': review}
    entry['entry_sha256'] = object_hash(entry)
    _validate(entry, len(entries) + 1, entry['previous_sha256'])
    encoded = _json(entry) + b'\n'
    if len(raw) + len(encoded) > MAX_LEDGER:
        raise ValueError('ledger exceeds size limit')
    atomic_bytes(ledger, raw + encoded)
    return entry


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
                    actual = sha256(_path(root, asset['path']))
                except (OSError, ValueError):
                    actual = None
                if actual != asset['sha256']:
                    changed[kind].append({'sequence': entry['sequence'], 'path': asset['path']})
    status = 'SOURCE_MODIFIED' if changed['references'] else 'STALE_ARTIFACT' if changed['outputs'] else 'VALID'
    return {'status': status, 'changed': changed}
