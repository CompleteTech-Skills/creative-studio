#!/usr/bin/env python3
"""Validate a 2D vector puppet clip, alone or against its rig (read-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

from rig_errors import MAX_JSON_BYTES, RigError, open_payload
from _vector2d_shared import decode_document
from vector_clip2d_contracts import (CLIP, EASING_MODES, LIMITS, PROPERTIES, VERSION, file_references,
                                     validate_against_rig, validate_contract)


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=[CLIP],
                validation_available=importlib.util.find_spec('jsonschema') is not None,
                properties=PROPERTIES, easing_modes=list(EASING_MODES), limits=LIMITS,
                implemented=['contract-validation', 'rig-reference-validation'],
                not_implemented=['curve-evaluation', 'path-morphing', 'lottie-export'], network_calls=False)


def _read(path, option):
    from _vector2d_shared import read_bytes
    return read_bytes(path, stage='vector-clip2d', code='VECTOR_CLIP2D_FILE', option=option,
                      max_bytes=MAX_JSON_BYTES, os_module=os, open_payload_fn=open_payload)


def _decode(path, option):
    return decode_document(path, stage='vector-clip2d', file_code='VECTOR_CLIP2D_FILE',
                           option=option, redact_duplicate=True, max_bytes=MAX_JSON_BYTES,
                           os_module=os, open_payload_fn=open_payload)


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
