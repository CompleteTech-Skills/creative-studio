#!/usr/bin/env python3
"""Validate Studio QA rubrics and run bounded atlas checks without review."""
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
    atlas = commands.add_parser('atlas', help='measure a sprite atlas against a rubric')
    atlas.add_argument('--atlas', required=True, help='sprite atlas image')
    atlas.add_argument('--rubric', required=True, help='Studio QA rubric JSON')
    atlas.add_argument('--profile', help='profile JSON (defaults to the standard profile)')
    args = parser.parse_args()
    if args.command == 'capabilities':
        print(json.dumps({'commands': ['capabilities', 'validate', 'atlas'], 'kind': 'studio-qa-rubric',
                          'schema_version': 1, 'rules': list(THRESHOLDS),
                          'evidence_scopes': ['fixture_gate', 'production_visual_review'],
                          'meaning': 'Atlas checks report measurements only; they do not establish visual approval.'}))
        return 0
    if args.command == 'atlas':
        try:
            from studio_qa_atlas import evaluate_atlas
            result = evaluate_atlas(args.atlas, args.rubric, args.profile)
            print(json.dumps(result, sort_keys=True))
            status = result.get('status') if isinstance(result, dict) else None
            if status == 'passed':
                return 0
            if status == 'unsupported':
                return 2
            return 1
        except RigError as exc:
            print(json.dumps({'status': 'invalid', 'error': exc.report}, sort_keys=True))
            return 1
        except (OSError, ValueError, RecursionError) as exc:
            print(json.dumps({'status': 'invalid', 'error': {
                'code': 'STUDIO_QA_INPUT', 'message': str(exc), 'stage': 'studio-qa'}}, sort_keys=True))
            return 1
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
