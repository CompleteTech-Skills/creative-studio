#!/usr/bin/env python3
"""Inspect and validate a spatial audio scene without rendering sound."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

from audio_spatial_contracts import (MAX_RECORD_BYTES, OUTPUT_MODES, SAMPLE_RATES,
                                     regular_input, schemas, validate_scene)
from rig_errors import decode_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validate = commands.add_parser('validate')
    validate.add_argument('--file', required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'capabilities':
            result = {'kinds': ['spatial-audio-scene'], 'sample_rates': SAMPLE_RATES,
                      'output_modes': OUTPUT_MODES, 'schema': schemas()['spatial-audio-scene.schema.json']}
        else:
            with regular_input(args.file) as (stream, _):
                data = stream.read(MAX_RECORD_BYTES + 1)
            if len(data) > MAX_RECORD_BYTES:
                raise ValueError('scene file exceeds size limit')
            # Bounds and sample order depend on the exact JSON values.
            scene = decode_json(data, max_bytes=MAX_RECORD_BYTES, parse_float=Decimal)
            result = validate_scene(scene, args.file.resolve().parent)
        print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, UnicodeError, RecursionError, InvalidOperation) as exc:
        print(f'validation failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
