"""List and validate subdivision and displacement request contracts."""
import argparse
import json
from pathlib import Path
import sys

from rig_errors import RigError, decode_json, require
from subd_retopo_contracts import KINDS, LIMITS, STAGE, VERSION, validate_contract


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), limits=dict(LIMITS),
                implemented=['contract-validation'],
                not_implemented=['subdivision', 'displacement-baking', 'reference-verification'], network_calls=False)


def validate_file(path):
    try:
        with Path(path).open('rb') as stream:
            payload = stream.read(LIMITS['record_bytes'] + 1)
    except (OSError, ValueError) as exc:
        raise RigError('SUBD_IO', 'Cannot read the request file.', stage=STAGE, asset='--file') from exc
    require(len(payload) <= LIMITS['record_bytes'], 'SUBD_LIMIT', 'Request file is too large.', stage=STAGE)
    try:
        value = decode_json(payload, max_bytes=LIMITS['record_bytes'])
    except RigError as exc:
        raise RigError(exc.report['code'], 'Invalid JSON request.', stage=STAGE, asset='--file') from None
    validate_contract(value)
    return dict(ok=True, kind=value['kind'], contract_valid=True, references_verified=False, executed=False)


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
