"""Describe the subdivision, retopology and displacement contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require
from subd_retopo_contracts import (BIT_DEPTHS, DISPLACEMENT, KINDS, LEGACY_LIMITS, LIMITS, OPERATIONS,
                                   UV_BOUNDARIES, VERSION, check_surface, file_references, is_legacy_request,
                                   validate_contract)


def capabilities():
    """Report what this version can do; no operation is available yet."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                operations={name: dict(available=False) for name in OPERATIONS}, limits=dict(LEGACY_LIMITS),
                record_limits=dict(LIMITS), uv_boundaries=list(UV_BOUNDARIES), bit_depths=list(BIT_DEPTHS),
                implemented=['contract-validation', 'strict-contract-validation', 'output-budget-check', 'hash-bound-payload-verification'],
                not_implemented=['subdivision', 'displacement-baking', 'reference-verification', *OPERATIONS],
                network_calls=False)


def _verified(root, identity, record, keep=False):
    """Compare one file with its declaration and return its bytes when they are to be kept."""
    digest, remaining, kept = hashlib.sha256(), int(record['bytes']), []
    with open_payload(root, record['path'], root_identity=identity) as (stream, info):
        require(info.st_size == record['bytes'], 'SUBD_RETOPO_SIZE', 'File size does not match its declaration.',
                stage='subd-retopo', expected=record['bytes'], observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            if keep:
                kept.append(chunk)
    require(not remaining and digest.hexdigest() == record['sha256'], 'SUBD_RETOPO_HASH',
            'File content does not match its declared SHA-256.', stage='subd-retopo')
    return b''.join(kept)


def _open_nonblocking(path, flags):
    return os.open(path, flags | getattr(os, 'O_NONBLOCK', 0))


def _read_record(path):
    """Read the caller's local file without applying portable payload naming rules."""
    try:
        with open(os.fspath(path), 'rb', opener=_open_nonblocking) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RigError('SUBD_RETOPO_IO', 'Expected a regular file.', stage='subd-retopo', asset='--file')
            return stream.read(MAX_JSON_BYTES + 1)
    except (OSError, ValueError) as exc:
        if isinstance(exc, RigError):
            raise
        reason = (os.strerror(exc.errno)
                  if isinstance(exc, OSError) and type(exc.errno) is int and exc.errno > 0 else None)
        message = 'Cannot read the file or folder: ' + reason if reason else 'Cannot read the input file.'
        raise RigError('SUBD_RETOPO_IO', message, stage='subd-retopo', asset='--file') from None


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    payload = _read_record(path)
    value = validate_contract(decode_json(payload, preserve_decimals=True))
    if is_legacy_request(value):
        require(len(payload) <= LEGACY_LIMITS['record_bytes'], 'SUBD_LIMIT', 'Request file is too large.',
                stage='subd-retopo')
        return dict(ok=True, kind=value['kind'], contract_valid=True, references_verified=False, executed=False)
    path = Path(path)
    try:
        has_root = True if root is None else os.path.isdir(root)
    except ValueError:
        has_root = False
    require(has_root, 'SUBD_RETOPO_ROOT', 'Choose an existing project directory.', stage='subd-retopo')
    try:
        directory = Path(os.path.realpath(path.parent))
        root = Path(os.path.realpath(root)) if root is not None else directory
    except ValueError:
        raise RigError('SUBD_RETOPO_ROOT', 'Choose an existing project directory.', stage='subd-retopo') from None
    require(root.is_dir(), 'SUBD_RETOPO_ROOT', 'Choose an existing project directory.', stage='subd-retopo')
    require(directory.is_relative_to(root), 'SUBD_RETOPO_PATH', 'Record is outside the selected project root.',
            stage='subd-retopo')
    info = root.stat()
    identity = info.st_dev, info.st_ino
    surface = value['surface'] if value['kind'] == DISPLACEMENT else None
    require(surface is None or surface['bytes'] <= MAX_JSON_BYTES, 'SUBD_RETOPO_LIMIT',
            'The subdivision spec is too large.', asset='/surface/bytes', stage='subd-retopo', expected=MAX_JSON_BYTES)
    files = {item['path']: item for item in file_references(value)}
    if surface is not None:
        content = _verified(root, identity, surface, keep=True)
        nested = decode_json(content, preserve_decimals=True)
        check_surface(value, nested)
        files.update((item['path'], item) for item in file_references(nested))
    for record in files.values():
        if record != surface:
            _verified(root, identity, record)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files),
                geometry_inspected=False, network_calls=False)


def _error(exc):
    """Drop text that can hold a local path: operating-system messages and repeated JSON keys."""
    cause = exc if isinstance(exc, OSError) else exc.__cause__
    report = getattr(exc, 'report', dict(code='SUBD_RETOPO_IO'))
    # Shared payload errors identify the file by name. Contract errors use field pointers.
    if report.get('stage') == 'rig':
        report = dict(report, asset=None)
        if report['code'] == 'RIG_PATH':
            return dict(report, message='Expected a portable path within the project.')
    if isinstance(cause, OSError):
        reason = os.strerror(cause.errno) if isinstance(cause.errno, int) else type(cause).__name__
        return dict(report, message='Cannot read the file or folder: ' + reason)
    if report['code'] == 'RIG_JSON_DUPLICATE':
        return dict(report, message='A JSON object repeats a key.')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contracts, limits and available operations.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Subdivision, retopology or displacement JSON document.')
    validate.add_argument('--root', help='Common root for every referenced path (default: record directory).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        print(json.dumps(dict(ok=False, error=_error(exc)), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
