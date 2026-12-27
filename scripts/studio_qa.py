#!/usr/bin/env python3
"""Validate a Studio QA rubric without performing measurements or review."""
import argparse
from decimal import Decimal, InvalidOperation
import math
import json
import os
import stat
import sys

from rig_errors import RigError, decode_json
from studio_qa_contracts import MAX_BYTES, THRESHOLDS, validate_rubric


def _decimal_number(token):
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise RigError('RIG_NONFINITE', 'Number exceeds the supported range.') from exc
    if not math.isfinite(float(value)):
        raise RigError('RIG_NONFINITE', 'Numbers must be finite.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validate = commands.add_parser('validate')
    validate.add_argument('--file', required=True)
    args = parser.parse_args()
    if args.command == 'capabilities':
        print(json.dumps({'commands': ['capabilities', 'validate'], 'kind': 'studio-qa-rubric',
                          'schema_version': 1, 'rules': list(THRESHOLDS),
                          'evidence_scopes': ['fixture_gate', 'production_visual_review'],
                          'meaning': 'Validation only; no measurement or visual review is performed.'}))
        return 0
    try:
        # Check the file type before opening to avoid blocking on pipes or devices.
        info = os.stat(args.file)
        if not stat.S_ISREG(info.st_mode):
            raise RigError('STUDIO_QA_FILE', 'Input must be a regular file.', stage='studio-qa')
        if info.st_size > MAX_BYTES:
            raise RigError('STUDIO_QA_LIMIT', 'Input exceeds the byte limit.', stage='studio-qa')
        with open(args.file, 'rb') as stream:
            payload = stream.read(MAX_BYTES + 1)
        document = decode_json(payload, max_bytes=MAX_BYTES, parse_float=_decimal_number)
        validate_rubric(document)
        print(json.dumps({'status': 'valid', 'kind': 'studio-qa-rubric',
                          'evidence_scope': document['evidence_scope'],
                          'meaning': 'Validation only; no measurement or visual review was performed.'}))
        return 0
    except RigError as exc:
        error = exc.report
    except (OSError, ValueError, RecursionError) as exc:
        error = {'code': 'STUDIO_QA_INPUT', 'message': str(exc), 'stage': 'studio-qa'}
    print(json.dumps({'status': 'invalid', 'error': error}))
    return 1


if __name__ == '__main__':
    sys.exit(main())
