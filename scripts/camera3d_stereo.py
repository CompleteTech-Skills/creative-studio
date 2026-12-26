"""Describe the stereo and 360 panorama contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import camera3d_contracts
from camera3d_stereo_contracts import (CAMERA, CUBE_FACES, DEFAULT_IPD_M, EYES, EYE_PLACEMENTS, KINDS, LAYOUTS,
                                       MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE, PACKINGS, PROJECTION_MODES,
                                       STAGE, VERSION, file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = camera3d_contracts.MAX_BYTES


def capabilities():
    """Report the contracts and conventions without importing or starting a tool."""
    configured = os.environ.get('HATCH_BLENDER')
    # As in rig_blender.find_blender: a file path, never a name to look up.
    blender = os.path.isfile(configured) if configured else shutil.which('blender') is not None
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                executables=dict(blender=dict(available=blender)),
                limits=dict(image_side_px=MAX_SIDE, image_pixels=MAX_PIXELS, record_bytes=MAX_RECORD_BYTES,
                            file_bytes=MAX_FILE_BYTES),
                defaults=dict(ipd_m=DEFAULT_IPD_M), projection_modes=list(PROJECTION_MODES),
                eye_order=list(EYES), eye_placements=list(EYE_PLACEMENTS),
                layouts=LAYOUTS, packings=list(PACKINGS),
                camera_axes=dict(right='+X', up='+Y', forward='-Z'), cube_faces=CUBE_FACES,
                implemented=['strict-contract-validation', 'hash-bound-file-verification'],
                not_implemented=['stereo-pair-solving', 'comfort-check', 'cubemap-reprojection',
                                 'horizon-leveling', 'stereo-packing', 'panorama-rendering', 'panorama-viewer'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'STEREO_IO'
        if isinstance(exc, RigError) and code.startswith('STEREO_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('STEREO_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _read_record(root, name, where, sha256=None):
    with _open(root, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'STEREO_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    require(sha256 in (None, hashlib.sha256(payload).hexdigest()), 'STEREO_HASH',
            'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _verify(root, value, prefix=''):
    """Check every file a valid record declares; return their paths."""
    paths = set()
    for where, item in file_references(value):
        where = prefix + where
        paths.add(item['path'])
        if 'kind' not in item:
            digest, remaining = hashlib.sha256(), item['bytes']
            with _open(root, item['path'], where) as (stream, info):
                require(info.st_size == remaining, 'STEREO_SIZE', 'File size does not match its declaration.',
                        stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
                # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
                while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                    remaining -= len(chunk)
                    digest.update(chunk)
            require(digest.hexdigest() == item['sha256'], 'STEREO_HASH',
                    'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
            continue
        document = _read_record(root, item['path'], where, item['sha256'])
        try:
            if item['kind'] == CAMERA:
                camera3d_contracts.validate(document, 'camera')
            else:
                validate_contract(document)
        except ValueError:
            # Camera3D messages repeat the rejected value.
            raise RigError('STEREO_REFERENCE', 'The referenced record is not valid. Validate it on its own.',
                           stage=STAGE, asset=where) from None
        require(all(document[name] == item[name] for name in ('kind', 'id', 'version')), 'STEREO_REFERENCE',
                'The referenced record has another kind, id or version.', stage=STAGE, asset=where)
        if item['kind'] != CAMERA:
            paths |= _verify(root, document, where)
    return paths


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    # realpath() leaves a link loop unresolved, so isdir() refuses it; Path.resolve() may raise.
    try:
        folder = Path(os.path.realpath(path.parent))
        root = folder if root is None else Path(os.path.realpath(root))
    except OSError:
        raise RigError('STEREO_IO', 'Cannot resolve the record or reference folder.', stage=STAGE) from None
    for directory, option in ((folder, 'The folder of --file'), (root, '--root')):
        require(os.path.isdir(directory), 'STEREO_IO', option + ' is not an existing folder.', stage=STAGE)
    value = validate_contract(_read_record(folder, path.name, '--file'))
    files = _verify(root, value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, references_verified=True, files=len(files), rendered=False,
                network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, layouts, limits and axis conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Stereo rig or panorama JSON document.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
