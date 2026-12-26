"""List the terrain contracts and validate erosion, watershed and biome records (read-only)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from rig_errors import RigError, decode_json, open_payload, require
from terrain_hydrology_contracts import (AXES, CHANNELS, D8_NEIGHBORS, KINDS, LIMITS, STAGE, VERSION,
                                         WEIGHT_SUM_TOLERANCE, validate_contract)

MAX_RECORD_BYTES = 1024**2


def capabilities():
    """Report the contracts and what is not built yet; the answer is the same on every computer."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), axes=AXES,
                d8_neighbors=D8_NEIGHBORS, channels=list(CHANNELS), weight_sum_tolerance=WEIGHT_SUM_TOLERANCE,
                limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES), implemented=['strict-contract-validation'],
                not_implemented=['droplet-erosion', 'thermal-slippage', 'pit-filling', 'flow-routing',
                                 'stream-order', 'biome-splat-map', 'contour-lines'],
                network_calls=False)


def _read(path):
    """Return the bytes of one regular file; no error contains its name or folder."""
    try:
        # On Windows, even resolving an over-long name can raise. A null byte is a ValueError.
        folder = Path(os.path.realpath(path.parent))
        with open_payload(folder, path.name) as (stream, _):
            return stream.read(MAX_RECORD_BYTES + 1)
    except (OSError, RuntimeError, ValueError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'TERRAIN_IO'
        message = {'RIG_MISSING_ASSET': 'There is no regular file at this path.',
                   'RIG_SYMLINK': 'Symbolic links are not opened.'}.get(code, 'Cannot safely open this file.')
        raise RigError(code, message, stage=STAGE, asset='--file') from None


def validate_file(path):
    """Validate one JSON record."""
    payload = _read(Path(path))
    require(len(payload) <= MAX_RECORD_BYTES, 'TERRAIN_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset='--file', expected=MAX_RECORD_BYTES)
    try:
        record = decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        code, message = exc.report['code'], exc.report['message']
        raise RigError(code, 'An object repeats a field name.' if code == 'RIG_JSON_DUPLICATE' else message,
                       stage=STAGE, asset='--file') from None
    value = validate_contract(record)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, terrain_computed=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, axes, channels and limits.')
    validate = commands.add_parser('validate', help='Validate one terrain record.')
    validate.add_argument('--file', required=True, help='Terrain JSON document.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
