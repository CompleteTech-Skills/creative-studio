#!/usr/bin/env python3
"""Inspect 2D vector contracts, bake a rest pose or pack a nine-slice frame."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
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
                implemented=['contract-validation', 'svg-binding', 'multi-dpi-baking', 'nine-slice-packing',
                            'shape-key-interpolation'],
                multi_dpi_rest_pose_only=True,
                not_implemented=['lottie-export', 'visual-review'],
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


def _list_arguments(argv):
    # argparse treats -1,2 as an option. Use --scales=-1,2 (or --margins=...)
    # so _integers reports the same error regardless of the negative item's position.
    args = []
    for arg in argv:
        if args and args[-1] in ('--scales', '--margins', '--frames') and arg.startswith('-') and arg[1:2].isdigit():
            args[-1] += '=' + arg
        else:
            args.append(arg)
    return args


def _frames(value):
    fields = [part.strip() for part in value.split(',')]
    result = []
    for part in fields:
        if not part or part.startswith('-'):
            raise RigError('VECTOR_RIG2D_ARGUMENT', 'Give --frames comma-separated non-negative finite numbers.',
                           stage='vector-rig2d')
        try:
            if part.isascii() and part.isdecimal():
                number = int(part)
            else:
                number = float(part)
                if not math.isfinite(number) or number < 0:
                    raise ValueError('bad frame')
        except ValueError:
            raise RigError('VECTOR_RIG2D_ARGUMENT', 'Give --frames comma-separated non-negative finite numbers.',
                           stage='vector-rig2d') from None
        result.append(number)
    return result


def _integers(value, option):
    fields = [part.strip() for part in value.split(',')]
    try:
        if all(part.isascii() and part.isdecimal() for part in fields):
            return [int(part) for part in fields]
    except ValueError:  # Integer conversion limit.
        pass
    raise RigError('VECTOR_RIG2D_ARGUMENT', f'Give {option} comma-separated whole numbers.', stage='vector-rig2d')


def _read_json(path, option):
    import rig_errors

    try:
        raw = _read(path)
        return rig_errors.decode_json(raw), hashlib.sha256(raw).hexdigest()
    except RigError as exc:
        if exc.report['code'] == 'RIG_JSON_DUPLICATE':
            raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage='vector-rig2d') from exc
        if exc.report['code'] == 'VECTOR_RIG2D_FILE':
            raise RigError('VECTOR_RIG2D_FILE', f'Give {option} a readable regular file.', stage='vector-rig2d') from exc
        raise


def _bake(args):
    from vector_multidpi_bake import bake_multidpi

    scales = _integers(args.scales, '--scales')
    if args.clip is None and args.frames is not None:
        raise RigError('VECTOR_RIG2D_ARGUMENT', 'Give --clip when specifying --frames.', stage='vector-rig2d')
    if args.clip is not None and args.frames is None:
        raise RigError('VECTOR_RIG2D_ARGUMENT', 'Give --frames when baking a clip.', stage='vector-rig2d')
    frames = None if args.frames is None else _frames(args.frames)
    rig, rig_sha256 = _read_json(args.rig, '--rig')
    if args.clip is None:
        return dict(ok=True, manifest=bake_multidpi(rig, scales, args.destination))
    clip, clip_sha256 = _read_json(args.clip, '--clip')
    return dict(ok=True, manifest=bake_multidpi(rig, scales, args.destination, clip=clip, frames=frames,
                                                 rig_sha256=rig_sha256, clip_sha256=clip_sha256))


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
    bake = commands.add_parser('bake-multidpi', help='Render a vector puppet rest pose or clip at each requested scale.')
    bake.add_argument('--rig', required=True, help='Vector puppet rig JSON document.')
    bake.add_argument('--clip', help='Optional transform-only vector puppet clip JSON document.')
    bake.add_argument('--frames', help='Comma-separated non-negative frame positions when baking a clip.')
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
