"""Describe the packaging dieline and fold plan contracts and validate their records (read-only).

This file cannot be called packaging.py: scripts/ comes first on the import path, so it would hide
the PyPI package "packaging" from every library that needs it, such as the one behind pygltflib.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from packaging_contracts import (CONVENTIONS, DIELINE, EDGE_KINDS, FACES, FLUTED, KINDS, LIMITS, MINIMUMS, PLAN,
                                 PRESETS, STAGE, TOLERANCES, VERSION, check_plan, file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=LIMITS, minimums=MINIMUMS, tolerances=TOLERANCES, edge_kinds=list(EDGE_KINDS),
                faces=list(FACES), substrate_presets=list(PRESETS), fluted_presets=list(FLUTED),
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'panel-poses',
                             'folds-at-a-time'],
                not_implemented=['dieline-drawing', 'panel-overlap-check', 'folded-meshes', 'folded-collision-check',
                                 'artwork', 'mesh-unfolding'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'PACKAGING_IO'
        if isinstance(exc, RigError) and code.startswith('PACKAGING_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('PACKAGING_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _decode(payload, where):
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _read_record(folder, name):
    where, limit = '--file', LIMITS['record_bytes']
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(limit + 1)
    require(len(payload) <= limit, 'PACKAGING_LIMIT', 'The JSON record is too large.', stage=STAGE, asset=where,
            expected=limit)
    return _decode(payload, where)


def _checked(root, item, where):
    """Yield the bytes of a declared file in pieces, then check its SHA-256."""
    digest, remaining = hashlib.sha256(), item['bytes']
    with _open(root, item['path'], where) as (stream, info):
        require(info.st_size == remaining, 'PACKAGING_SIZE', 'File size does not match its declaration.',
                stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            yield chunk
    require(digest.hexdigest() == item['sha256'], 'PACKAGING_HASH',
            'File content does not match its declared SHA-256.', stage=STAGE, asset=where)


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'PACKAGING_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def read_dieline(plan, root):
    """Return the dieline that a valid fold plan names, after checking its bytes, itself and the plan's use of it."""
    where = '/dieline'
    value = _decode(b''.join(_checked(_folder(root, 'The asset root'), plan['dieline'], where)), where)
    try:
        require(isinstance(value, dict) and value.get('kind') == DIELINE, 'PACKAGING_KIND',
                'Expected a packaging-dieline-spec.', stage=STAGE)
        validate_contract(value)
    except RigError as exc:
        report = exc.report
        raise RigError('PACKAGING_DIELINE', 'The dieline is not valid itself. Validate it on its own.', stage=STAGE,
                       asset=where, observed=dict(code=report['code'], asset=report['asset'])) from None
    check_plan(plan, value)
    return value


def _verify(root, value):
    """Check the exact bytes of every file a valid record declares; return how many there are."""
    seen = set()
    if value['kind'] == PLAN:
        read_dieline(value, root)
        seen.add(value['dieline']['path'])
    for where, item in file_references(value):
        if item['path'] not in seen:
            seen.add(item['path'])
            for _ in _checked(root, item, where):
                pass
    return len(seen)


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = _verify(root, value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=True, files=files, panel_overlaps_checked=False,
                network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.partition('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Dieline or fold plan JSON record.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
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
