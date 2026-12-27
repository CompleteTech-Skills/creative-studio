"""List the CAD/CAM contracts and validate CAD/CAM records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from cad_cam_contracts import (CONVENTIONS, DIALECTS, KINDS, LIMITS, POCKET_STRATEGIES, SUPPORT_STYLES, VERSION,
                               file_references, validate_contract)
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, portable_name, require

# Shared readers put a repeated key, a file name or a local path in these messages.
PRIVATE_MESSAGES = {'RIG_JSON_DUPLICATE': 'An object repeats a field name.',
                    'RIG_PAYLOAD_IO': 'The file cannot be read.'}


def capabilities():
    """Report the contracts and what is not built yet; the answer is the same on every computer."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                dialects=list(DIALECTS), pocket_strategies=list(POCKET_STRATEGIES),
                support_styles=list(SUPPORT_STYLES), limits=LIMITS,
                implemented=['strict-contract-validation', 'hash-bound-payload-verification'],
                not_implemented=['mill-toolpaths', 'gcode-export', 'sheet-nesting', 'print-support-generation',
                                 'print-estimation', 'enclosure-joint-generation'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open a file under root; errors name its place in the document or its option, never the file."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except RigError as exc:
        exc.report['asset'] = where
        raise
    except RuntimeError:
        # Before Python 3.13, Path.resolve() reports a link loop this way.
        raise RigError('RIG_SYMLINK', 'The path contains a link loop.', stage='cad-cam', asset=where) from None


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    # realpath() leaves a link loop unresolved, so is_dir() refuses it; Path.resolve() may raise.
    folder = Path(os.path.realpath(path.parent))
    root = folder if root is None else Path(os.path.realpath(root))
    for directory, option in ((root, '--root'), (folder, 'The folder of --file')):
        require(directory.is_dir(), 'CAD_CAM_FOLDER', option + ' is not an existing folder.', stage='cad-cam')
    try:
        portable_name(path.name)
    except RigError:
        # A path written for another system can be one single name here.
        raise RigError('CAD_CAM_PATH', 'Give --file a path to a file with a portable name.', stage='cad-cam',
                       asset='--file') from None
    require(not path.is_symlink(), 'RIG_SYMLINK', '--file is a symbolic link.', stage='cad-cam', asset='--file')
    with _open(folder, path.name, '--file') as (stream, _):
        payload = stream.read(MAX_JSON_BYTES + 1)
    # decode_json rejects NaN and Infinity, numbers that overflow to infinity, and duplicate keys.
    value = validate_contract(decode_json(payload))
    files = {item['path']: (where, item) for where, item in file_references(value)}
    for name, (where, record) in files.items():
        digest, remaining = hashlib.sha256(), record['bytes']
        with _open(root, name, where) as (stream, info):
            require(info.st_size == remaining, 'CAD_CAM_SIZE_MISMATCH', 'File size does not match its declaration.',
                    stage='cad-cam', expected=remaining, observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == record['sha256'], 'CAD_CAM_HASH',
                'File content does not match its declared SHA-256.', stage='cad-cam', asset=where)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files), geometry_inspected=False,
                network_calls=False)


def _report(exc):
    if not isinstance(exc, RigError):
        # str(exc) of an OSError contains the path.
        return dict(code='CAD_CAM_IO', message='Cannot read the file: ' + (exc.strerror or 'unknown error'))
    return dict(exc.report, message=PRIVATE_MESSAGES.get(exc.report['code'], exc.report['message']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List contracts, units, limits and what is not built yet.')
    validate = commands.add_parser('validate', help='Validate one CAD/CAM record and the files it declares.')
    validate.add_argument('--file', required=True, help='CAD/CAM JSON document.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        print(json.dumps(dict(ok=False, error=_report(exc)), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
