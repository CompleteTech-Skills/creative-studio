#!/usr/bin/env python3
"""Inspect and validate offline robotics records; no simulation is performed."""
import argparse
from decimal import Decimal, DecimalException
import json
import sys

from robotics_sim_contracts import MAX_FILE_BYTES, MODALITIES, SCHEMAS, validate


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON property')
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    check = commands.add_parser('validate')
    check.add_argument('--file', required=True)
    args = parser.parse_args()
    if args.command == 'capabilities':
        print(json.dumps({'schema_version': 1, 'record_kinds': list(SCHEMAS),
                          'modalities': MODALITIES, 'max_file_bytes': MAX_FILE_BYTES,
                          'simulation': False}, indent=2))
        return 0
    try:
        with open(args.file, 'rb') as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('file exceeds size limit')
        record = json.loads(data.decode('utf-8'), object_pairs_hook=_object, parse_float=Decimal,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('non-finite number')))
        validate(record)
    except (OSError, UnicodeError, ValueError, RecursionError, DecimalException) as exc:
        print(f'invalid: {exc}', file=sys.stderr)
        return 1
    print(json.dumps({'valid': True, 'kind': record['kind']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
