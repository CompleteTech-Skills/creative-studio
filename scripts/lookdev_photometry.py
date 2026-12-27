"""Describe the LookDev photometry contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from lookdev_contracts import MAX_RESOURCE_BYTES
from lookdev_photometry_contracts import (COLORSPACES, CONVENTIONS, IES_STANDARDS, KINDS, LIMITS, OBSERVERS,
                                          SCOPE_MODES, STAGE, SYMMETRY_ANGLES_DEG, TILT_POLICIES, VERSION,
                                          file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require


def capabilities():
    """Report the contracts and what is not built yet; the answer is the same on every computer."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                ies_standards=list(IES_STANDARDS), tilt_policies=list(TILT_POLICIES),
                symmetry_horizontal_angles_deg=SYMMETRY_ANGLES_DEG, observers=list(OBSERVERS),
                colorspaces=list(COLORSPACES), scope_modes=list(SCOPE_MODES),
                limits=dict(LIMITS, record_bytes=MAX_RESOURCE_BYTES),
                implemented=['strict-contract-validation', 'hash-bound-file-verification'],
                not_implemented=['ies-parsing', 'spectral-integration', 'colorchecker-calibration', 'exposure-scopes',
                                 'light-metering'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, ValueError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'PHOTOMETRY_IO'
        if isinstance(exc, RigError) and code.startswith('PHOTOMETRY_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('PHOTOMETRY_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _read_record(folder, name):
    with _open(folder, name, '--file') as (stream, _):
        payload = stream.read(MAX_RESOURCE_BYTES + 1)
    require(len(payload) <= MAX_RESOURCE_BYTES, 'PHOTOMETRY_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset='--file', expected=MAX_RESOURCE_BYTES)
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset='--file') from None


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'PHOTOMETRY_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = {}
    for where, item in file_references(value):
        files.setdefault(item['path'], (where, item))
    for name, (where, record) in files.items():
        digest, remaining = hashlib.sha256(), record['bytes']
        with _open(root, name, where) as (stream, info):
            require(info.st_size == remaining, 'PHOTOMETRY_SIZE', 'File size does not match its declaration.',
                    stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == record['sha256'], 'PHOTOMETRY_HASH',
                'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=True, files=len(files), file_content_parsed=False,
                network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, conventions, limits and what is not built yet.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Luminaire, spectrum or scope JSON document.')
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
