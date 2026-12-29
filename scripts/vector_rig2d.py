#!/usr/bin/env python3
"""Inspect 2D vector contracts, bake a rest pose or pack a nine-slice frame."""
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
                implemented=['contract-validation', 'svg-binding', 'multi-dpi-baking', 'nine-slice-packing'],
                multi_dpi_rest_pose_only=True,
                not_implemented=['path-morphing', 'lottie-export', 'visual-review'],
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


def _list_arguments(argv):
    # argparse treats -1,2 as an option. Use --scales=-1,2 (or --margins=...)
    # so _integers reports the same error regardless of the negative item's position.
    args = []
    for arg in argv:
        if args and args[-1] in ('--scales', '--margins') and arg.startswith('-') and arg[1:2].isdigit():
            args[-1] += '=' + arg
        else:
            args.append(arg)
    return args


def _integers(value, option):
    fields = [part.strip() for part in value.split(',')]
    try:
        if all(part.isascii() and part.isdecimal() for part in fields):
            return [int(part) for part in fields]
    except ValueError:  # Integer conversion limit.
        pass
    raise RigError('VECTOR_RIG2D_ARGUMENT', f'Give {option} comma-separated whole numbers.', stage='vector-rig2d')


def _bake(args):
    import rig_errors
    from vector_multidpi_bake import bake_multidpi

    scales = _integers(args.scales, '--scales')
    try:
        rig = rig_errors.decode_json(_read(args.rig))
    except RigError as exc:
        if exc.report['code'] == 'RIG_JSON_DUPLICATE':
            raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage='vector-rig2d') from exc
        if exc.report['code'] == 'VECTOR_RIG2D_FILE':
            raise RigError('VECTOR_RIG2D_FILE', 'Give --rig a readable regular file.', stage='vector-rig2d') from exc
        raise
    return dict(ok=True, manifest=bake_multidpi(rig, scales, args.destination))


def _pack(args):
    from PIL import Image
    from vector_nineslice import pack_nineslice

    margins = None if args.margins is None else _integers(args.margins, '--margins')
    try:
        return dict(ok=True, metadata=pack_nineslice(args.input, args.destination, margins=margins))
    except RigError:
        raise
    except ValueError as exc:
        raise RigError('VECTOR_RIG2D_INPUT', str(exc), stage='vector-rig2d') from exc
    except Image.DecompressionBombError as exc:
        raise RigError('VECTOR_RIG2D_INPUT', 'Image exceeds the pixel limit.', stage='vector-rig2d') from exc


def _render(args):
    if not args.destination:
        raise RigError('VECTOR_RIG2D_OUTPUT', 'Give --destination a directory name.', stage='vector-rig2d')
    try:
        return _bake(args) if args.command == 'bake-multidpi' else _pack(args)
    except ImportError as exc:
        raise RigError('VECTOR_RIG2D_DEPENDENCY', 'Install the image dependencies from requirements-delivery.txt.',
                       stage='vector-rig2d') from exc
    except OSError as exc:
        message = ('Use an existing destination with unused output names and hard-link support.'
                   if args.command == 'bake-multidpi' else
                   'Use a new destination in an existing directory that supports exclusive publication.')
        raise RigError('VECTOR_RIG2D_OUTPUT', message, stage='vector-rig2d') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contracts and what is not implemented yet.')
    validate = commands.add_parser('validate', help='Validate one puppet rig, Lottie export profile or 9-slice pack.')
    validate.add_argument('--file', required=True, help='2D vector rig JSON document.')
    bake = commands.add_parser('bake-multidpi', help='Render a vector puppet rest pose at each requested scale.')
    bake.add_argument('--rig', required=True, help='Vector puppet rig JSON document.')
    bake.add_argument('--scales', required=True, help='Distinct comma-separated integer scales, e.g. 1,2,4.')
    bake.add_argument('--destination', required=True, help='Existing directory with unused sheet and manifest names.')
    pack = commands.add_parser('pack-nineslice', help='Pack a PNG or SVG frame with fixed corners.')
    pack.add_argument('--input', required=True, help='PNG or SVG frame.')
    pack.add_argument('--margins', metavar='LEFT,TOP,RIGHT,BOTTOM', help='Fixed borders in pixels (default: detect).')
    pack.add_argument('--destination', required=True, help='New directory under an existing parent.')
    args = parser.parse_args(_list_arguments(sys.argv[1:] if argv is None else argv))
    try:
        if args.command == 'capabilities':
            result = capabilities()
        elif args.command == 'validate':
            result = validate_file(args.file)
        else:
            result = _render(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
