"""Inspect and validate declarative cloud and particle contracts offline."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import math
import operator
import sys
from pathlib import Path

from rig_errors import RigError, decode_json, require
from vfx_volumetrics_contracts import (DEFAULT_LIMITS, KINDS, STAGE, VERSION,
                                       _preflight, schemas, validate_contract)


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                limits=dict(DEFAULT_LIMITS), implemented=['contract-validation'],
                not_implemented=['simulation', 'compositor', 'cache-writing'], network_calls=False)


def _normalize_numbers(value, schema, path=''):
    """Check decimal tokens against the v1 schema before rounding to native floats."""
    if isinstance(value, dict) and 'properties' in schema:
        for key, child in schema['properties'].items():
            if key in value:
                value[key] = _normalize_numbers(value[key], child, f'{path}/{key}')
    elif isinstance(value, list) and 'items' in schema:
        for index, item in enumerate(value):
            value[index] = _normalize_numbers(item, schema['items'], f'{path}/{index}')
    elif isinstance(value, Decimal):
        for key, compare in (('minimum', operator.ge), ('maximum', operator.le),
                             ('exclusiveMinimum', operator.gt)):
            if key in schema:
                require(compare(value, Decimal(str(schema[key]))), 'VFX_VOLUMETRICS_CONTRACT',
                        'Number outside bounds.', stage=STAGE, asset=path)
        native = float(value)
        require(math.isfinite(native), 'VFX_VOLUMETRICS_JSON', 'Number must be finite.', stage=STAGE, asset=path)
        if schema.get('type') == 'integer':
            require(native.is_integer() and value == Decimal.from_float(native),
                    'VFX_VOLUMETRICS_CONTRACT', 'Expected an exact integer.', stage=STAGE, asset=path)
        # Only the validation copy needs a float. Keep positive decimals above
        # the strict zero bound even when conversion underflows.
        if native == 0 and schema.get('exclusiveMinimum') == 0 and value > 0:
            return math.nextafter(0.0, 1.0)
        return native
    return value


def validate_file(path):
    try:
        with Path(path).open('rb') as stream:
            payload = stream.read(DEFAULT_LIMITS['input_bytes'] + 1)
    except (OSError, ValueError) as exc:
        raise RigError('VFX_VOLUMETRICS_IO', 'Cannot read input file.', stage=STAGE) from exc
    require(len(payload) <= DEFAULT_LIMITS['input_bytes'], 'VFX_VOLUMETRICS_LIMIT',
            'Input exceeds the byte limit.', stage=STAGE)

    try:
        value = decode_json(payload, max_bytes=DEFAULT_LIMITS['input_bytes'], parse_float=Decimal)
    except (RigError, InvalidOperation) as exc:
        raise RigError('VFX_VOLUMETRICS_JSON', 'Invalid JSON.', stage=STAGE) from exc
    if isinstance(value, dict) and value.get('kind') in KINDS:
        # Bound particle arrays before visiting their elements. Validation rechecks
        # voxel products once decimal dimensions have become native numbers.
        _preflight(value)
        _normalize_numbers(value, schemas()[value['kind'] + '.schema.json'])
    validate_contract(value)
    return dict(ok=True, schema_version=1, kind=value['kind'], contract_valid=True,
                simulated=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validate = commands.add_parser('validate')
    validate.add_argument('--file', required=True)
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
