#!/usr/bin/env python3
"""Inspect photometry request capabilities or validate a bounded JSON file."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import os
import stat
import sys

from lookdev_photometry_contracts import KINDS, MAX_SAMPLES, bounded_decimal, validate
from rig_errors import RigError, decode_json, require

MAX_BYTES = 1024 * 1024


def parse_decimal(token):
    # Bound precision and exponent before exact grid arithmetic.
    require(len(token) <= 1024, 'PHOTOMETRY_LIMIT', 'Decimal is too long.')
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise RigError('PHOTOMETRY_LIMIT', 'Decimal is outside supported precision.') from exc
    require(bounded_decimal(value), 'PHOTOMETRY_LIMIT', 'Decimal is outside supported precision.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    check = commands.add_parser('validate')
    check.add_argument('--file', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'capabilities':
            result = {'schema_version': 1, 'kinds': list(KINDS), 'max_input_bytes': MAX_BYTES,
                      'max_spectral_samples': MAX_SAMPLES}
        else:
            fd = os.open(args.file, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES,
                        'PHOTOMETRY_LIMIT', 'Input must be a regular file of at most 1 MiB.')
                data = stream.read(MAX_BYTES + 1)
                require(len(data) <= MAX_BYTES, 'PHOTOMETRY_LIMIT', 'Input exceeds 1 MiB.')
            request = decode_json(data, max_bytes=MAX_BYTES, parse_float=parse_decimal)
            validate(request)
            result = {'valid': True, 'kind': request['kind']}
        print(json.dumps(result, allow_nan=False))
        return 0
    except (RigError, OSError, ValueError, RecursionError) as exc:
        print(json.dumps({'valid': False, 'error': str(exc)}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
