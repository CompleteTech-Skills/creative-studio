"""Describe and validate optical glass catalogs and lens prescriptions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import optics_contracts


def capabilities():
    """Report the offline optical contracts; no tracing or calibration is performed."""
    return {
        'schema_version': 1,
        'kinds': list(optics_contracts.schemas()),
        'implemented': ['glass-catalog-validation', 'prescription-validation'],
        'not_implemented': ['ray-tracing', 'lens-mesh-generation', 'glass-calibration'],
        'network_calls': False,
    }


def validate_file(path, catalog_path=None):
    """Read and validate a single glass catalog or prescription JSON record."""
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('Cannot read a valid UTF-8 JSON document from --file.') from exc
    catalog = None
    if catalog_path is not None:
        try:
            catalog = json.loads(Path(catalog_path).read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError('Cannot read a valid UTF-8 JSON document from --catalog.') from exc
    return optics_contracts.validate(value, catalog)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the supported optical contracts.')
    validate = commands.add_parser('validate', help='Validate one glass catalog or prescription.')
    validate.add_argument('--file', required=True, help='Glass catalog or prescription JSON document.')
    validate.add_argument('--catalog', help='Glass catalog JSON required when validating a prescription.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.catalog)
    except (ValueError, TypeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
