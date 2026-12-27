"""Inspect and validate declarative cloud and particle contracts offline."""
import argparse
import json
import sys
from pathlib import Path

from rig_errors import RigError, require
from vfx_volumetrics_contracts import DEFAULT_LIMITS, KINDS, STAGE, VERSION, validate_contract


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                limits=dict(DEFAULT_LIMITS), implemented=['contract-validation'],
                not_implemented=['simulation', 'compositor', 'cache-writing'], network_calls=False)


def validate_file(path):
    try:
        with Path(path).open('rb') as stream:
            payload = stream.read(DEFAULT_LIMITS['input_bytes'] + 1)
    except (OSError, ValueError) as exc:
        raise RigError('VFX_VOLUMETRICS_IO', 'Cannot read input file.', stage=STAGE) from exc
    require(len(payload) <= DEFAULT_LIMITS['input_bytes'], 'VFX_VOLUMETRICS_LIMIT',
            'Input exceeds the byte limit.', stage=STAGE)

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'VFX_VOLUMETRICS_JSON', 'Duplicate JSON field.', stage=STAGE)
            result[key] = value
        return result

    try:
        value = json.loads(payload, object_pairs_hook=pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError('non-finite number')))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise RigError('VFX_VOLUMETRICS_JSON', 'Invalid JSON.', stage=STAGE) from exc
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
