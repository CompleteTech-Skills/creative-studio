#!/usr/bin/env python3
"""Describe the volumetric VFX contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require
from vfx_volumetrics_contracts import (EFFECTS, GOBO_PATTERNS, KINDS, LIMITS, POINT_COLUMNS, STAGE, VELOCITY_EXPORTS,
                                       VERSION, file_references, validate_contract)

OPERATIONS = ('volume-field-synthesis', 'god-ray-render', 'splash-surfacing', 'debris-fracture',
              *(name.replace('_', '-') for name in EFFECTS), 'flipbook-bake')


def capabilities():
    """Report what this version can do; no operation is available yet."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), limits=dict(LIMITS),
                point_layouts=list(POINT_COLUMNS), velocity_exports=list(VELOCITY_EXPORTS),
                gobo_patterns=list(GOBO_PATTERNS), operations={name: dict(available=False) for name in OPERATIONS},
                implemented=['strict-contract-validation', 'hash-bound-payload-verification'], network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one payload; errors name its place in the record, never a local path."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:
        code = exc.report['code'] if isinstance(exc, RigError) else 'VFX_IO'
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('VFX_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _folder(path, code, message):
    try:
        path = Path(path).resolve()
        found = path.is_dir()
    except (OSError, RuntimeError):  # Python 3.12 reports a link loop as RuntimeError.
        found = False
    require(found, code, message, stage=STAGE)
    return path


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    directory = _folder(path.parent, 'VFX_IO', 'The folder of the record does not exist.')
    root = directory if root is None else _folder(root, 'VFX_ROOT', 'Choose an existing project directory.')
    require(directory.is_relative_to(root), 'VFX_PATH', 'The record is outside the selected project root.',
            stage=STAGE)
    with _open(root, (directory / path.name).relative_to(root).as_posix(), None) as (stream, _):
        payload = stream.read(MAX_JSON_BYTES + 1)
    try:
        value = decode_json(payload)  # Rejects anything over the shared limit.
    except RigError as exc:
        if exc.report['code'] != 'RIG_JSON_DUPLICATE':
            raise
        raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage=STAGE) from None
    files = {}
    for where, item in file_references(validate_contract(value)):
        files.setdefault(item['path'], (where, item))
    for name, (where, item) in files.items():
        digest, remaining = hashlib.sha256(), item['bytes']
        with _open(root, name, where) as (stream, info):
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while info.st_size == item['bytes'] and remaining and (
                    chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(info.st_size == item['bytes'], 'VFX_SIZE', 'File size does not match its declaration.', asset=where,
                stage=STAGE, expected=item['bytes'], observed=info.st_size)
        require(digest.hexdigest() == item['sha256'], 'VFX_HASH',
                'File content does not match its declared SHA-256.', asset=where, stage=STAGE)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files), payload_contents_inspected=False,
                network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contracts, limits and available operations.')
    validate = commands.add_parser('validate', help='Validate one volumetric VFX record and the files it declares.')
    validate.add_argument('--file', required=True, help='Volumetric VFX JSON document.')
    validate.add_argument('--root', help='Common root for every referenced path (default: record directory).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
