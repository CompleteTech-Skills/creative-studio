"""List the sewing pattern and cloth material contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from cloth_pattern_contracts import (CONVENTIONS, KINDS, LENGTH_TOLERANCE_M, LIMITS, MIN_EDGE_M, MIN_GAP_M, STAGE,
                                     VERSION, file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = 4 * 1024**2


def capabilities():
    """Report the contracts and what is not built yet; the answer is the same on every computer."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES),
                tolerances=dict(shortest_edge_m=MIN_EDGE_M, smallest_gap_m=MIN_GAP_M,
                                seam_length_difference_m=LENGTH_TOLERANCE_M),
                implemented=['strict-contract-validation', 'hash-bound-payload-verification',
                             'simple-panel-meshing-python-api'],
                not_implemented=['internal-cutout-and-dart-meshing', 'tack-meshing', 'seam-stitching', 'cloth-simulation', 'body-collision',
                                 'blender-drape', 'fabric-textures'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record or its option, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'CLOTH_PATTERN_IO'
        if isinstance(exc, RigError) and code.startswith('CLOTH_PATTERN_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('CLOTH_PATTERN_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'CLOTH_PATTERN_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def _read_record(folder, name):
    with _open(folder, name, '--file') as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'CLOTH_PATTERN_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset='--file', expected=MAX_RECORD_BYTES)
    try:
        # This rejects NaN and Infinity, numbers that overflow to infinity, and duplicate keys.
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset='--file') from None


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = {item['path']: (where, item) for where, item in file_references(value)}
    for name, (where, record) in files.items():
        digest, remaining = hashlib.sha256(), record['bytes']
        with _open(root, name, where) as (stream, info):
            require(info.st_size == remaining, 'CLOTH_PATTERN_SIZE', 'File size does not match its declaration.',
                    stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
            # Stable metadata can still disagree with the number of bytes the stream returns.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
            require(remaining == 0 and not stream.read(1), 'CLOTH_PATTERN_SIZE',
                    'File size does not match its declaration.', stage=STAGE, asset=where, expected=record['bytes'])
        require(digest.hexdigest() == record['sha256'], 'CLOTH_PATTERN_HASH',
                'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files), simulated=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List contracts, conventions, limits and what is not built yet.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Sewing pattern or cloth material JSON document.')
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
