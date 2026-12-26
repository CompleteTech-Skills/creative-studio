#!/usr/bin/env python3
"""Report NLA support and validate NLA curves and timelines (read-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from nla_contracts import (BLEND_MODES, EXTRAPOLATION_MODES, HANDLE_MODES, KINDS, LIMITS, VERSION,
                           validate_contract)
from rig_errors import MAX_JSON_BYTES, RigError, decode_json


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS.values()),
                validation_available=all(importlib.util.find_spec(name) for name in ('jsonschema', 'PIL')),
                handle_modes=list(HANDLE_MODES), extrapolation_modes=list(EXTRAPOLATION_MODES),
                blend_modes=list(BLEND_MODES), limits=LIMITS, implemented=['contract-validation'],
                not_implemented=['curve-evaluation', 'strip-blending', 'motion-path', 'contact-lock',
                                 'glb-export', 'blender-sync'],
                network_calls=False)


def validate_file(path):
    with Path(path).open('rb') as stream:
        # decode_json rejects anything over the shared limit.
        value = validate_contract(decode_json(stream.read(MAX_JSON_BYTES + 1)))
    counts = (dict(keyframes=len(value['keyframes'])) if value['kind'] == KINDS['fcurve'] else
              dict(tracks=len(value['tracks']), strips=sum(len(track['strips']) for track in value['tracks'])))
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, **counts, clips_resolved=False, payloads_verified=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the NLA contracts and what is not implemented yet.')
    validate = commands.add_parser('validate', help='Validate one NLA F-curve or timeline document.')
    validate.add_argument('--file', required=True, help='NLA JSON document.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        error = exc.report
    except OSError as exc:
        error = dict(code='NLA_IO', message=str(exc))
    print(json.dumps(dict(ok=False, error=error), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
