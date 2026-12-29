#!/usr/bin/env python3
"""Validate a 2D vector puppet clip, alone or against its rig (read-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload
from vector_clip2d_contracts import (CLIP, EASING_MODES, LIMITS, PROPERTIES, VERSION, file_references,
                                     validate_against_rig, validate_contract)


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=[CLIP],
                validation_available=importlib.util.find_spec('jsonschema') is not None,
                properties=PROPERTIES, easing_modes=list(EASING_MODES), limits=LIMITS,
                implemented=['contract-validation', 'rig-reference-validation'],
                not_implemented=['curve-evaluation', 'path-morphing', 'lottie-export'], network_calls=False)


def _read(path, option):
    reason = f'Give {option} the path of a regular file, not a folder or a symbolic link.'
    try:
        # Check the original spelling before Path drops trailing separators or a final dot.
        info = os.lstat(path)
        path = Path(path)
        folder = Path(os.path.realpath(path.parent, strict=True))
        if stat.S_ISREG(info.st_mode) and folder.is_dir():
            with open_payload(folder, path.name) as (stream, _):
                return stream.read(MAX_JSON_BYTES + 1)
    except (OSError, RuntimeError, ValueError) as exc:  # RigError is a ValueError.
        failure = exc if isinstance(exc, OSError) else exc.__cause__
        if isinstance(failure, OSError) and failure.strerror:
            reason = f'{option}: {failure.strerror}'
    # The messages caught above can repeat a local path, so they are not passed on.
    raise RigError('VECTOR_CLIP2D_FILE', 'Cannot read the document. ' + reason, stage='vector-clip2d')


def _decode(path, option):
    # decode_json rejects anything over the shared limit, duplicate keys and numbers that are not finite.
    payload = _read(path, option)
    try:
        return decode_json(payload)
    except RigError as exc:
        code = exc.report['code']
        message = 'A JSON object repeats a key.' if code == 'RIG_JSON_DUPLICATE' else exc.report['message']
        raise RigError(code, f'{option}: {message}', stage='vector-clip2d') from exc


def validate_file(path, rig=None):
    value = _decode(path, '--file')
    if rig is None:
        validate_contract(value)
    else:
        validate_against_rig(value, _decode(rig, '--rig'))
    used = {key['easing'] for track in value['tracks'] for key in track['keyframes']}
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, tracks=len(value['tracks']),
                keyframes=sum(len(track['keyframes']) for track in value['tracks']),
                easing_modes=[mode for mode in EASING_MODES if mode in used],
                files=len({item['path'] for _, item in file_references(value)}),
                # Only the rig's IDs are compared, so its own validity stays unmeasured.
                rig_references_checked=rig is not None, rig_contract_valid=None,
                payloads_verified=False, network_calls=False)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's message can contain the user's file paths.
        raise RigError('VECTOR_CLIP2D_ARGUMENT', 'Invalid command arguments.', stage='vector-clip2d',
                       correction='Use --help to check the command syntax.')


def main(argv=None):
    parser = _ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contract and what is not implemented yet.')
    validate = commands.add_parser('validate', help='Validate one puppet clip.')
    validate.add_argument('--file', required=True, help='Clip JSON document.')
    validate.add_argument('--rig', help='Rig JSON document; checks that the clip fits it.')
    try:
        args = parser.parse_args(argv)
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.rig)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
