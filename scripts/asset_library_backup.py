"""Offline verification of portable AssetLibrary backup receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from asset_library import read_source_bytes
from asset_library_contracts import canonical_bytes
from asset_library_storage import Storage
from rig_errors import RigError, decode_json

_RECEIPT_FIELDS = frozenset(('schema_version', 'kind', 'snapshot', 'versions', 'blobs', 'bytes'))
_MAX_RECEIPT_BYTES = 16 * 1024
_MAX_BLOBS = 1_048_576
_HASH = re.compile(r'[0-9a-f]{64}\Z')


def _receipt(value, *, label):
    if not isinstance(value, dict) or set(value) != _RECEIPT_FIELDS:
        raise RigError('ASSET_BACKUP_RECEIPT', label + ' must contain exactly the backup receipt fields.')
    if (type(value['schema_version']) is not int or value['schema_version'] != 1 or
            type(value['kind']) is not str or value['kind'] != 'asset-library-backup' or
            type(value['snapshot']) is not str or not _HASH.fullmatch(value['snapshot']) or
            type(value['versions']) is not int or not 0 <= value['versions'] <= 4096 or
            type(value['blobs']) is not int or not 0 <= value['blobs'] <= _MAX_BLOBS or
            type(value['bytes']) is not int or not 0 <= value['bytes'] <= 1024 ** 3):
        raise RigError('ASSET_BACKUP_RECEIPT', label + ' contains invalid receipt types or values.')
    return value


def _read_json(path, *, label):
    try:
        payload = read_source_bytes(path, _MAX_RECEIPT_BYTES)
        value = decode_json(payload, max_bytes=_MAX_RECEIPT_BYTES, strict_container_depth=True)
    except (RigError, OSError, ValueError) as exc:
        raise RigError('ASSET_BACKUP_RECEIPT', label + ' is missing, unreadable, oversized or invalid JSON.') from exc
    if canonical_bytes(value) != payload:
        raise RigError('ASSET_BACKUP_RECEIPT', label + ' must use canonical JSON encoding.')
    return value


def verify_backup(backup_directory, receipt):
    """Compare a retained receipt with a backup and its canonical contents.

    ``receipt`` is either a mapping returned by ``AssetLibrary.backup()`` or a
    path to the separately retained canonical JSON receipt. No index is opened
    or rebuilt: the measurement comes from verified immutable records.
    """
    if isinstance(receipt, (str, Path)):
        supplied = _receipt(_read_json(receipt, label='Supplied receipt'), label='Supplied receipt')
    else:
        supplied = _receipt(receipt, label='Supplied receipt')

    try:
        root = Path(backup_directory).absolute()
        holder = type('BackupRoot', (), {'root': root})()
        storage = Storage(holder)
        storage.validate_ready()
        manifests, blobs, _, snapshot = storage.materialize()
        measured = dict(schema_version=1, kind='asset-library-backup', snapshot=snapshot,
                        versions=len(manifests), blobs=len(blobs),
                        bytes=sum(len(payload) for payload in blobs.values()))
        stored = _receipt(_read_json(root / 'backup.json', label='Backup receipt'),
                          label='Backup receipt')
    except RigError as exc:
        raise RigError('ASSET_BACKUP_DAMAGED', 'Backup damage: canonical data integrity check failed: ' + str(exc)) from exc
    except (OSError, ValueError, TypeError) as exc:
        raise RigError('ASSET_BACKUP_DAMAGED', 'Backup damage: canonical data integrity check failed.') from exc

    if stored != measured:
        raise RigError('ASSET_BACKUP_DAMAGED', 'Backup receipt does not describe its canonical contents.')
    if supplied != measured:
        raise RigError('ASSET_BACKUP_MISMATCH', 'Supplied receipt does not match this intact backup.')
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description='Verify a moved AssetLibrary backup against a retained receipt.')
    parser.add_argument('backup_directory')
    parser.add_argument('receipt', help='path to the separately retained backup JSON receipt')
    args = parser.parse_args(argv)
    try:
        result = verify_backup(args.backup_directory, args.receipt)
    except RigError as exc:
        print(json.dumps(exc.report, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
