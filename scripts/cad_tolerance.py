#!/usr/bin/env python3
"""Inspect and validate offline CAD feature control and tolerance stack records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cad_tolerance_contracts import schemas, validate_contract


def capabilities():
    """Describe the local contract checks without loading CAD or solver libraries."""
    return dict(
        schema_version=1,
        contracts=list(schemas()),
        units='metres',
        distributions=['normal', 'uniform', 'triangular'],
        limits=dict(monte_carlo_samples=100000),
        implemented=['feature-control-frame-validation', 'directional-stack-spec-validation'],
        not_implemented=['tolerance-analysis', 'cad-geometry', 'solver-execution'],
        network_calls=False,
    )


def validate_file(path):
    """Read and validate one JSON contract document, reporting no local paths."""
    try:
        with Path(path).open('r', encoding='utf-8') as stream:
            document = json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f'nonfinite JSON number {value}')))
    except (OSError, UnicodeError):
        raise ValueError('Cannot read --file. Give a readable JSON file.') from None
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON at line {exc.lineno}, column {exc.colno}.') from None
    except ValueError as exc:
        raise ValueError(f'Invalid JSON number: {exc}.') from None
    result = validate_contract(document)
    kind = result.get('kind') if isinstance(result, dict) else None
    if kind is None:
        kind = result.get('type') if isinstance(result, dict) else 'valid'
    return dict(ok=True, schema_version=1, kind=kind, contract_valid=True, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report CAD tolerance contracts and supported limits.')
    validate = commands.add_parser('validate', help='Validate one CAD tolerance JSON record.')
    validate.add_argument('--file', required=True, help='Feature control frame or directional stack JSON file.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
    except (ValueError, TypeError, KeyError) as exc:
        print(json.dumps(dict(ok=False, error=dict(code='CAD_TOLERANCE_INVALID', message=str(exc))), indent=2),
              file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
