#!/usr/bin/env python3
"""Inspect and validate version-one NLA timeline and curve documents."""
from __future__ import annotations

import argparse
import json
import sys

from nla_contracts import KINDS, LIMITS, validate_contract
from rig_errors import RigError, read_json


def capabilities():
    """Return the offline contract surface without loading an animation engine."""
    return dict(schema_version=1, contracts=list(KINDS), schema_draft='2020-12',
                limits=dict(LIMITS), implemented=['schema-validation', 'timeline-validation'],
                not_implemented=['curve-sampling', 'strip-blending', 'playback'], network_calls=False)


def validate_file(path):
    """Read and validate one bounded document, retaining no mutable caller state."""
    try:
        document = read_json(path)
    except OSError:
        raise RigError('NLA_IO', 'Cannot read the requested document.', stage='nla', asset='--file') from None
    result = validate_contract(document)
    return dict(valid=True, kind=result['kind'], schema_version=1,
                evidence_scope='document schema and local timeline relationships only')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List supported NLA contracts and limits.')
    validate = commands.add_parser('validate', help='Validate one NLA curve or timeline document.')
    validate.add_argument('--file', required=True, help='NLA JSON document.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
    except RigError as exc:
        print(json.dumps(dict(valid=False, error=exc.report), sort_keys=True, allow_nan=False), file=sys.stderr)
        return 2
    except OSError:
        error = RigError('NLA_IO', 'Cannot read the requested document.', stage='nla', asset='--file')
        print(json.dumps(dict(valid=False, error=error.report), sort_keys=True, allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
