"""Inspect packaging contract capabilities and validate carton JSON records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from packaging_contracts import KINDS, SCHEMAS, validate_document


def capabilities():
    """Return the supported offline contract names and schema metadata."""
    return {
        'schema_version': 1,
        'contracts': list(KINDS),
        'schemas': {name: schema for name, schema in SCHEMAS.items()},
        'implemented': ['dieline-contract-validation', 'fold-plan-contract-validation'],
        'not_implemented': ['polygon-layout', 'fold-evaluation'],
        'network_calls': False,
    }


def validate_files(paths):
    """Validate one packaging record, or paired records with cross references."""
    documents = []
    for path in paths:
        try:
            with Path(path).open('r', encoding='utf-8') as stream:
                documents.append(json.load(stream))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f'Cannot read valid JSON from input file {len(documents) + 1}.') from exc
    if len(documents) > 2:
        raise ValueError('Provide one document or a dieline and fold plan pair.')
    validated = []
    if len(documents) == 2:
        # The contract layer owns the semantic relationship checks.
        result = validate_document(documents[0], related=documents[1])
        other = validate_document(documents[1], related=documents[0])
        validated.extend((result, other))
    else:
        validated.append(validate_document(documents[0]))
    return {'ok': True, 'schema_version': 1, 'documents': validated, 'network_calls': False}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError('Invalid arguments. See --help for usage.') from None


def main(argv=None):
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List supported carton contracts.')
    validate = commands.add_parser('validate', help='Validate a dieline or fold plan.')
    validate.add_argument('--file', required=True, action='append',
                          help='JSON contract file; repeat twice to check document references.')
    try:
        args = parser.parse_args(argv)
        result = capabilities() if args.command == 'capabilities' else validate_files(args.file)
    except (ValueError, TypeError, KeyError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
