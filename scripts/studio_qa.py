#!/usr/bin/env python3
"""Validate Studio QA rubrics and run bounded atlas checks without review."""
import argparse
import json
import os
import stat
import sys

from rig_errors import RigError, decode_json, portable_name
from studio_qa_contracts import MAX_BYTES, THRESHOLDS, decimal_number, validate_rubric

PROVENANCE_MEANING = (
    'Provenance checks inspect recorded hashes and lineage only; '
    'they are read-only and never grant visual approval.'
)


def _handle_provenance(args):
    from studio_provenance_ledger import history, verify

    if args.provenance_command == 'verify':
        verification = verify(args.ledger, args.root)
        result = {
            'command': 'provenance verify',
            **verification,
            'meaning': PROVENANCE_MEANING,
        }
        print(json.dumps(result, sort_keys=True))
        return 0 if verification.get('status') == 'VALID' else 1

    try:
        output_path = portable_name(args.output)
    except RigError as exc:
        print(json.dumps({
            'command': 'provenance trace',
            'status': 'INVALID_OUTPUT_PATH',
            'output': args.output,
            'error': exc.report,
            'meaning': PROVENANCE_MEANING,
        }, sort_keys=True))
        return 1

    verification = verify(args.ledger, args.root)
    if verification.get('status') == 'INVALID_RECORD':
        print(json.dumps({
            'command': 'provenance trace',
            'status': 'INVALID_RECORD',
            'output': output_path,
            'verification': verification,
            'reason': verification.get('reason'),
            'revisions': [],
            'meaning': PROVENANCE_MEANING,
        }, sort_keys=True))
        return 1

    try:
        entries = history(args.ledger)
    except ValueError as exc:
        invalid = {'status': 'INVALID_RECORD', 'reason': str(exc)}
        print(json.dumps({
            'command': 'provenance trace',
            'status': 'INVALID_RECORD',
            'output': output_path,
            'verification': invalid,
            'reason': str(exc),
            'revisions': [],
            'meaning': PROVENANCE_MEANING,
        }, sort_keys=True))
        return 1

    revisions = []
    for entry in entries:
        matching_outputs = [item for item in entry['outputs'] if item['path'] == output_path]
        if matching_outputs:
            revisions.append({
                'sequence': entry['sequence'],
                'entry_sha256': entry['entry_sha256'],
                'previous_sha256': entry['previous_sha256'],
                'request_sha256': entry['request_sha256'],
                'seed': entry['seed'],
                'references': entry['references'],
                'transforms': entry['transforms'],
                'output': matching_outputs[0],
                'review': entry['review'],
            })

    if not revisions:
        status = 'OUTPUT_NOT_FOUND'
        returncode = 1
    else:
        status = verification.get('status')
        returncode = 0 if status == 'VALID' else 1

    print(json.dumps({
        'command': 'provenance trace',
        'status': status,
        'output': output_path,
        'verification': verification,
        'revisions': revisions,
        'meaning': PROVENANCE_MEANING,
    }, sort_keys=True))
    return returncode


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
    provenance = commands.add_parser('provenance', help='verify or trace a provenance ledger offline')
    provenance_commands = provenance.add_subparsers(dest='provenance_command', required=True)
    prov_verify = provenance_commands.add_parser('verify', help='rehash all recorded ledger revisions')
    prov_verify.add_argument('--ledger', required=True, help='provenance ledger JSONL file')
    prov_verify.add_argument('--root', required=True, help='asset root directory')
    prov_trace = provenance_commands.add_parser('trace', help='trace revisions recording a relative output path')
    prov_trace.add_argument('--ledger', required=True, help='provenance ledger JSONL file')
    prov_trace.add_argument('--root', required=True, help='asset root directory')
    prov_trace.add_argument('--output', required=True, help='portable relative output path to trace')
    args = parser.parse_args()
    if args.command == 'capabilities':
        print(json.dumps({'commands': ['capabilities', 'validate', 'atlas', 'provenance'], 'kind': 'studio-qa-rubric',
                          'schema_version': 1, 'rules': list(THRESHOLDS),
                          'evidence_scopes': ['fixture_gate', 'production_visual_review'],
                          'meaning': 'Atlas checks report measurements only; they do not establish visual approval.'}))
        return 0
    if args.command == 'provenance':
        return _handle_provenance(args)
    if args.command == 'atlas':
        try:
            from PIL import Image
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
        except (OSError, ValueError, RecursionError, Image.DecompressionBombError) as exc:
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
        document = decode_json(payload, max_bytes=MAX_BYTES, parse_float=decimal_number)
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
