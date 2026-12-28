"""Describe and validate tree and wind contracts without generating assets."""
import argparse
import json
from pathlib import Path
import sys

from botany_contracts import JsonFloat, KINDS, LIMITS, PHYLLOTAXIS, PRESETS, validate_contract
from rig_errors import RigError, decode_json


def capabilities():
    return dict(schema_version=1, contracts=list(KINDS), presets=list(PRESETS), phyllotaxis=list(PHYLLOTAXIS),
                limits=LIMITS, wind_direction='unit vector [X, Z]', phase_units='radians',
                implemented=['contract-validation'], not_implemented=['geometry', 'animation', 'leaf', 'vine'],
                network_calls=False)


def validate_file(path):
    try:
        with Path(path).open('rb') as source:
            payload = source.read(LIMITS['record_bytes'] + 1)
    except (OSError, ValueError):
        raise RigError('BOTANY_IO', 'Cannot read the input file.', stage='botany', asset='--file') from None
    value = validate_contract(decode_json(payload, max_bytes=LIMITS['record_bytes'], parse_float=JsonFloat))
    return dict(ok=True, schema_version=1, kind=value['kind'])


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
        print(json.dumps(dict(ok=False, error=exc.report)), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
