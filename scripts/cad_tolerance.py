"""Describe the datum frame, geometric tolerance and stack-up contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from cad_tolerance_contracts import (CHARACTERISTICS, CONVENTIONS, DATUM_LABELS, DIRECTION_TOLERANCE, DISTRIBUTIONS,
                                     KINDS, LIMITS, LOCATED, MIN_SAMPLES, MODIFIERS, SAME_AXIS_M, SIZE_DEPENDENT,
                                     STAGE, SURFACES, UNILATERAL_SIDES, VERSION, file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = 1024 * 1024


def _datums(characteristic):
    if characteristic == 'flatness':
        return 'none'
    return 'fix-the-place' if characteristic in LOCATED else 'fix-the-direction'


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES), minimums=dict(sample_count=MIN_SAMPLES),
                tolerances=dict(direction=DIRECTION_TOLERANCE, same_axis_m=SAME_AXIS_M),
                characteristics={name: dict(
                    zones={geometry: list(zones) for geometry, zones in geometries.items()}, datums=_datums(name),
                    material_modifiers=list(MODIFIERS) if name in SIZE_DEPENDENT else ['RFS'])
                    for name, geometries in CHARACTERISTICS.items()},
                surfaces=list(SURFACES), unilateral_sides=list(UNILATERAL_SIDES), datum_labels=list(DATUM_LABELS),
                distributions=list(DISTRIBUTIONS),
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'datum-frames',
                             'virtual-condition', 'contributor-statistics'],
                not_implemented=['datum-fitting', 'deviation-measurement', 'bonus-tolerance', 'stack-up-analysis',
                                 'monte-carlo', 'perturbed-geometry', 'drawing-callouts'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'CAD_TOLERANCE_IO'
        if isinstance(exc, RigError) and code.startswith('CAD_TOLERANCE_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('CAD_TOLERANCE_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'CAD_TOLERANCE_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _verify(root, value):
    """Check the exact bytes of every file a valid record declares; return how many there are."""
    files = {}
    for where, item in file_references(value):
        files.setdefault(item['path'], (where, item))
    for where, item in files.values():
        digest, remaining = hashlib.sha256(), item['bytes']
        with _open(root, item['path'], where) as (stream, info):
            require(info.st_size == remaining, 'CAD_TOLERANCE_SIZE', 'File size does not match its declaration.',
                    stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == item['sha256'], 'CAD_TOLERANCE_HASH',
                'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    return len(files)


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'CAD_TOLERANCE_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = _verify(root, value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=True, files=files, geometry_inspected=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Geometric tolerance or tolerance stack-up JSON record.')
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
