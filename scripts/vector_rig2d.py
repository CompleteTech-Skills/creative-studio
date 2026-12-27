#!/usr/bin/env python3
"""List the 2D vector rig contracts and validate one document (read-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload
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
    reason = 'Give --file the path of a regular file, not a folder or a symbolic link.'
    try:
        info = os.lstat(path)
        path = Path(path)
        # Resolve the parent strictly so missing, looping or non-directory segments before ".." fail as the OS does.
        folder = Path(os.path.realpath(path.parent, strict=True))
        if stat.S_ISREG(info.st_mode) and folder.is_dir():
            with open_payload(folder, path.name) as (stream, _):
                return stream.read(MAX_JSON_BYTES + 1)
    except (OSError, RuntimeError, ValueError) as exc:  # RigError is a ValueError.
        failure = exc if isinstance(exc, OSError) else exc.__cause__
        if isinstance(failure, OSError) and failure.strerror:
            reason = failure.strerror
    # The messages caught above can repeat a local path, so they are not passed on.
    raise RigError('VECTOR_RIG2D_FILE', 'Cannot read the document: ' + reason, stage='vector-rig2d')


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
    # decode_json rejects anything over the shared limit, duplicate keys and numbers that are not finite.
    try:
        value = decode_json(_read(path))
    except RigError as exc:
        if exc.report['code'] != 'RIG_JSON_DUPLICATE':
            raise
        raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage='vector-rig2d') from exc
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
