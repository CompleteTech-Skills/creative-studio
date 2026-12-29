"""List the plant contracts and validate tree, leaf, vine and wind records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from botany_contracts import (AXES, JsonFloat, KEYS_PER_CYCLE, KINDS, LIMITS, MAX_RECORD_BYTES, PHYLLOTAXIS,
                              PRESETS, SILHOUETTES, STAGE, STANDALONE_LIMITS, STANDALONE_UNIT_TOLERANCE, TREE, WIND,
                              TEXTURE_SIZES, THINNEST_PER_HEIGHT, UNIT_TOLERANCE, VERSION, file_references,
                              validate_contract)
from rig_errors import RigError, decode_json, open_payload, require


def capabilities():
    """Report the contracts and what is not built yet; the answer is the same on every computer."""
    plant = dict(implementation_version=VERSION, contracts=list(KINDS), axes=AXES,
                 presets=list(PRESETS), silhouettes=list(SILHOUETTES), phyllotaxis=PHYLLOTAXIS,
                 texture_sizes_px=list(TEXTURE_SIZES), limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES),
                 tolerances=dict(unit=UNIT_TOLERANCE, thinnest_twig_per_height=THINNEST_PER_HEIGHT,
                                 keys_per_cycle=KEYS_PER_CYCLE),
                 implemented=['strict-contract-validation', 'hash-bound-payload-verification'],
                 not_implemented=['tree-growth', 'bark-meshes', 'leaf-textures', 'crowns', 'vine-growth',
                                  'wind-animation', 'blender-scatter'])
    # The original v1 fields describe standalone records, including phases in radians.
    return dict(schema_version=1, contracts=[TREE, WIND], presets=list(PRESETS), phyllotaxis=list(PHYLLOTAXIS),
                limits=STANDALONE_LIMITS, wind_direction='unit vector [X, Z]', phase_units='radians',
                tolerances=dict(unit=STANDALONE_UNIT_TOLERANCE),
                implemented=['contract-validation'], not_implemented=['geometry', 'animation', 'leaf', 'vine'],
                network_calls=False, plant=plant)


@contextmanager
def _open(root, name, where):
    """Open a declared payload under root, reporting only its place in the record."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, ValueError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'BOTANY_IO'
        if isinstance(exc, RigError) and code.startswith('BOTANY_'):
            raise
        # Other messages can hold the name or an operating-system message with the full path.
        message = {'RIG_MISSING_ASSET': 'There is no regular file at this path.',
                   'RIG_SYMLINK': 'Symbolic links are not opened.',
                   'RIG_PAYLOAD_CHANGED': 'This file changed while it was read.'}.get(
                       code, 'Cannot safely open this file.')
        raise RigError(code, message, stage=STAGE, asset=where) from None


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        # Check traversal before realpath can discard a non-directory followed by "..".
        if os.path.isdir(path):
            return Path(os.path.realpath(path, strict=True))
    except (OSError, RuntimeError, ValueError):
        pass
    raise RigError('BOTANY_IO', 'Cannot find this folder.', stage=STAGE, asset=option)


def _open_nonblocking(path, flags):
    return os.open(path, flags | getattr(os, 'O_NONBLOCK', 0))


def _read_record(path):
    """Read the caller's local file. Only paths inside the record must be portable."""
    try:
        with open(os.fspath(path), 'rb', opener=_open_nonblocking) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError('Expected a regular file.')
            payload = stream.read(MAX_RECORD_BYTES + 1)
    except (OSError, ValueError):
        raise RigError('BOTANY_IO', 'Cannot read the input file.', stage=STAGE, asset='--file') from None
    try:
        return decode_json(payload, max_bytes=MAX_RECORD_BYTES, parse_float=JsonFloat)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        code, message = exc.report['code'], exc.report['message']
        raise RigError(code, 'An object repeats a field name.' if code == 'RIG_JSON_DUPLICATE' else message,
                       stage=STAGE, asset='--file') from None


def _verify(root, where, record):
    """Compare the size and the SHA-256 of one declared file."""
    digest, remaining = hashlib.sha256(), record['bytes']
    with _open(root, record['path'], where) as (stream, info):
        require(info.st_size == remaining, 'BOTANY_SIZE', 'File size does not match its declaration.', stage=STAGE,
                asset=where, expected=remaining, observed=info.st_size)
        # A regular file can report a stable size that differs from the readable stream.
        while remaining and (chunk := stream.read(min(1024**2, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
        require(remaining == 0, 'BOTANY_SIZE', 'File ended before its declared size.', stage=STAGE,
                asset=where, expected=record['bytes'], observed=record['bytes'] - remaining)
        require(not stream.read(1), 'BOTANY_SIZE', 'File exceeds its declared size.', stage=STAGE,
                asset=where, expected=record['bytes'], observed=record['bytes'] + 1)
    require(digest.hexdigest() == record['sha256'], 'BOTANY_HASH',
            'File content does not match its declared SHA-256.', stage=STAGE, asset=where)


def validate_file(path, root=None):
    """Validate one JSON record and the exact bytes of every file it declares under root."""
    value = validate_contract(_read_record(path))
    if 'units' in value:
        return dict(ok=True, schema_version=1, kind=value['kind'])
    files = {record['path']: (where, record) for where, record in reversed(file_references(value))}
    if files:
        folder = _folder(os.path.dirname(path) or '.', '--file') if root is None else _folder(root, '--root')
        for where, record in files.values():
            _verify(folder, where, record)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=len(files), plant_built=False, network_calls=False)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes rejected arguments in its message, even for subcommands.
        raise RigError('BOTANY_USAGE', 'Invalid arguments. See --help for usage.', stage=STAGE) from None


def main(argv=None):
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, presets, axes and limits.')
    validate = commands.add_parser('validate', help='Validate one plant record and the files it declares.')
    validate.add_argument('--file', required=True, help='Tree, leaf, vine or wind JSON document.')
    validate.add_argument('--root', help='Folder that every declared path starts from (default: folder of --file).')
    try:
        args = parser.parse_args(argv)
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
