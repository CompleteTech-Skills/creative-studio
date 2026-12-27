"""Inspect and validate bounded fabrication request contracts offline."""
import argparse
from decimal import Decimal, DecimalException
import json
import sys

from cad_cam_contracts import MAX_JSON_BYTES, SCHEMAS, validate_spec
from rig_errors import RigError, decode_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validate = commands.add_parser('validate')
    validate.add_argument('--file', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            result = {'schema_version': 1, 'kinds': sorted(SCHEMAS), 'max_json_bytes': MAX_JSON_BYTES,
                      'implemented': ['contract-validation'], 'network_calls': False}
        else:
            with open(args.file, 'rb') as stream:
                payload = stream.read(MAX_JSON_BYTES + 1)
            result = validate_spec(decode_json(payload, max_bytes=MAX_JSON_BYTES,
                                               parse_float=Decimal))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        error = exc.report
    except (OSError, UnicodeError, ValueError, RecursionError, DecimalException) as exc:
        error = {'code': 'CAD_CAM_INPUT', 'message': str(exc)}
    print(json.dumps({'ok': False, 'error': error}, indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
