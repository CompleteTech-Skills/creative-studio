#!/usr/bin/env python3
"""List the 2D vector rig contracts and validate one document (read-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

from rig_errors import MAX_JSON_BYTES, RigError, open_payload
from _vector2d_shared import decode_document, read_bytes
from vector_rig2d_contracts import (EASING_MODES, KINDS, LAYER_MODES, LIMITS, OMITTED_FEATURES, PIVOT_SOURCES,
                                    PROFILE, RIG, STROKE_WIDTH_MODES, UNSUPPORTED_FEATURE_POLICIES, VERSION,
                                    VERTEX_MODES, file_references, validate_contract)


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                validation_available=importlib.util.find_spec('jsonschema') is not None,
                pivot_sources=list(PIVOT_SOURCES), vertex_modes=list(VERTEX_MODES),
                stroke_width_modes=list(STROKE_WIDTH_MODES), omitted_features=list(OMITTED_FEATURES),
                layer_modes=list(LAYER_MODES), easing_modes=list(EASING_MODES),
                unsupported_feature_policies=list(UNSUPPORTED_FEATURE_POLICIES), limits=LIMITS,
                implemented=['contract-validation'],
                not_implemented=['svg-binding', 'path-morphing', 'lottie-export', 'multi-dpi-baking',
                                 'nine-slice-packing', 'visual-review'],
                network_calls=False)


def _read(path):
    return read_bytes(path, stage='vector-rig2d', code='VECTOR_RIG2D_FILE', max_bytes=MAX_JSON_BYTES,
                      os_module=os, open_payload_fn=open_payload)


def _counts(value):
    if value['kind'] == RIG:
        targets = [target for key in value['shape_keys'] for target in key['targets']]
        sizes = {path['id']: [len(subpath['vertices']) for subpath in path['outline']] for path in value['paths']}
        return dict(bones=len(value['bones']), paths=len(value['paths']), shape_keys=len(value['shape_keys']),
                    omitted_features=len(value['omitted_features']),
                    # False means that a morph has to split segments first.
                    shape_key_vertices_match=all([len(subpath['vertices']) for subpath in target['outline']] ==
                                                 sizes[target['path']] for target in targets))
    if value['kind'] == PROFILE:
        return dict(layer_names=len(value['layer_mapping']['names']), rig_checked=False)
    return dict(frames=len(value['frames']), scales=len(value['scales']))


def validate_file(path):
    value = decode_document(path, stage='vector-rig2d', file_code='VECTOR_RIG2D_FILE', redact_duplicate=True,
                            max_bytes=MAX_JSON_BYTES, os_module=os, open_payload_fn=open_payload)
    validate_contract(value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, **_counts(value), files=len({item['path'] for _, item in file_references(value)}),
                payloads_verified=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contracts and what is not implemented yet.')
    validate = commands.add_parser('validate', help='Validate one puppet rig, Lottie export profile or 9-slice pack.')
    validate.add_argument('--file', required=True, help='2D vector rig JSON document.')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
