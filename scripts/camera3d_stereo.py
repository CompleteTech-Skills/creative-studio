"""Describe the stereo and 360 panorama contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys

import camera3d_contracts
from camera3d_stereo_contracts import (CAMERA, CUBE_FACES, DEFAULT_IPD_M, EYES, EYE_PLACEMENTS, KINDS, LAYOUTS,
                                       MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE, PACKINGS, PROJECTION_MODES,
                                       STAGE, VERSION, decode_record, file_references, is_request, register_path,
                                       validate_document, validate_request)
from rig_errors import RigError, decode_json, open_payload, portable_name, require

MAX_RECORD_BYTES = camera3d_contracts.MAX_BYTES


def capabilities():
    """Report the contracts and conventions without importing or starting a tool."""
    configured = os.environ.get('HATCH_BLENDER')
    # As in rig_blender.find_blender: a file path, never a name to look up.
    blender = os.path.isfile(configured) if configured else shutil.which('blender') is not None
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                validation=dict(schema_version=1, kinds=list(KINDS), max_pixels=MAX_PIXELS),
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


def _read_input(path):
    """Standalone requests accept local filenames. Never expose reader errors."""
    try:
        return camera3d_contracts._read_payload(path)
    except FileNotFoundError:
        code = 'RIG_MISSING_ASSET'
    except camera3d_contracts.DocumentSymlinkError:
        code = 'RIG_SYMLINK'
    except camera3d_contracts.DocumentSizeError:
        raise RigError('STEREO_LIMIT', 'The JSON record is too large.', stage=STAGE,
                       asset='--file', expected=MAX_RECORD_BYTES) from None
    except (OSError, RuntimeError, ValueError):
        code = 'STEREO_IO'
    raise RigError(code, 'Cannot safely open this file.', stage=STAGE, asset='--file')


def _decode_record(payload, where, sha256=None, *, camera=False):
    require(len(payload) <= MAX_RECORD_BYTES, 'STEREO_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    digest = hashlib.sha256(payload).hexdigest()
    require(sha256 in (None, digest), 'STEREO_HASH',
            'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    try:
        return (decode_json(payload) if camera else decode_record(payload)), digest
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _verify(root, value, paths, referenced, prefix=''):
    """Check every declared file against the same root and path map."""
    for where, item in file_references(value):
        where = prefix + where
        referenced.add(register_path(paths, item, where))
        if 'kind' not in item:
            digest, remaining = hashlib.sha256(), item['bytes']
            with _open(root, item['path'], where) as (stream, info):
                require(info.st_size == remaining, 'STEREO_SIZE', 'File size does not match its declaration.',
                        stage=STAGE, asset=where, observed=info.st_size)
                # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
                while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                    remaining -= len(chunk)
                    digest.update(chunk)
            require(digest.hexdigest() == item['sha256'], 'STEREO_HASH',
                    'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
            continue
        with _open(root, item['path'], where) as (stream, _):
            payload = stream.read(MAX_RECORD_BYTES + 1)
        document, _ = _decode_record(payload, where, item['sha256'], camera=item['kind'] == CAMERA)
        try:
            if item['kind'] == CAMERA:
                camera3d_contracts.validate(document, 'camera')
            else:
                validate_document(document, asset=where)
        except ValueError as exc:
            if isinstance(exc, RigError) and exc.report['code'] == 'RIG_NONFINITE':
                raise
            # Camera3D messages repeat the rejected value.
            raise RigError('STEREO_REFERENCE', 'The referenced record is not valid. Validate it on its own.',
                           stage=STAGE, asset=where) from None
        require(all(document[name] == item[name] for name in ('kind', 'id', 'version')), 'STEREO_REFERENCE',
                'The referenced record has another kind, id or version.', stage=STAGE, asset=where)
        if item['kind'] != CAMERA:
            if (value['layout'] == 'vr180_sbs' and value['eye_placement'] == 'fixed'
                    and document['projection_mode'] == 'off_axis'):
                require(document['convergence_distance_m'] > document.get('ipd_m', DEFAULT_IPD_M) / 2,
                        'STEREO_CONVERGENCE', 'For fixed VR180 eyes the convergence distance must exceed half the IPD.',
                        stage=STAGE, asset=where + '/convergence_distance_m')
            _verify(root, document, paths, referenced, where)


def _resolve_directory(directory, option):
    """Verify the original directory (including components crossed by ..) before resolving."""
    require(os.path.isdir(directory), 'STEREO_IO', option + ' is not an existing folder.', stage=STAGE)
    parts = Path(directory).parts
    for index, part in enumerate(parts):
        if part == '..' and index > 0:
            require(os.path.isdir(Path(*parts[:index])), 'STEREO_IO',
                    option + ' is not an existing folder.', stage=STAGE)
    try:
        resolved = Path(os.path.realpath(directory, strict=True))
    except (OSError, ValueError):
        raise RigError('STEREO_IO', 'Cannot resolve the record or reference folder.', stage=STAGE) from None
    require(os.path.isdir(resolved), 'STEREO_IO', option + ' is not an existing folder.', stage=STAGE)
    return resolved


def _relative_under_root(folder, name, root):
    """Return the root-relative POSIX spelling of folder/name when it lies under root."""
    target = folder / name
    if target.is_relative_to(root):
        return target.relative_to(root).as_posix()
    current, tail = folder, [name]
    while True:
        try:
            same = os.path.samefile(current, root)
        except OSError:
            return None
        if same:
            return PurePosixPath(*reversed(tail)).as_posix()
        parent = current.parent
        if parent == current:
            return None
        tail.append(current.name)
        current = parent


class RequestError(ValueError):
    """Standalone requests keep the original CLI failure status and message prefix."""


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    parent, name = os.path.split(os.fspath(path))
    folder = _resolve_directory(parent or '.', 'The folder of --file')
    root = folder if root is None else _resolve_directory(os.fspath(root), '--root')
    document, digest = _decode_record(_read_input(path), '--file')
    if is_request(document):
        try:
            validate_request(document)
        except ValueError as exc:
            raise RequestError('Validation failed: ' + str(exc)) from None
        return dict(valid=True, kind=document['kind'], schema_version=1)
    try:
        portable_name(name)
    except RigError:
        raise RigError('RIG_PATH', 'Cannot safely open this file.', stage=STAGE, asset='--file') from None
    value = validate_document(document, asset='--file')
    files, referenced = {}, set()
    relative = _relative_under_root(folder, name, root)
    if relative is not None:
        register_path(files, dict(path=relative, sha256=digest), '--file')
    _verify(root, value, files, referenced)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, references_verified=True, files=len(referenced), rendered=False,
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
    except RequestError as exc:
        print(exc, file=sys.stderr)
        return 1
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
