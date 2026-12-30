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
import tempfile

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
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'stereo-packing'],
                not_implemented=['stereo-pair-solving', 'comfort-check', 'cubemap-reprojection',
                                 'horizon-leveling', 'panorama-rendering', 'panorama-viewer'],
                network_calls=False)


def pack_images(left_path, right_path, mode, destination, *, half_size=False, eye_order='left-first'):
    """Preflight local PNG files before decode and publish one complete output."""
    # Keep imaging packages out of validation and capability discovery.
    from PIL import Image
    import camera3d_stereo_pack
    import atomic_publish

    images, stage = [], None
    try:
        for path in (left_path, right_path):
            info = os.stat(path)
            require(info.st_size <= MAX_FILE_BYTES, 'STEREO_LIMIT',
                    'An input image exceeds the file byte limit.', stage=STAGE, asset='--left/--right',
                    expected=MAX_FILE_BYTES, observed=info.st_size)
            image = Image.open(path, formats=('PNG',))
            images.append(image)
            require(image.format == 'PNG', 'STEREO_IMAGE', 'Inputs must be PNG images.',
                    stage=STAGE, asset='--left/--right')
            require(getattr(image, 'n_frames', 1) == 1, 'STEREO_IMAGE', 'Inputs must contain one frame.',
                    stage=STAGE, asset='--left/--right')
            require(image.mode == 'RGB', 'STEREO_IMAGE', 'Inputs must be 8-bit RGB PNG images.',
                    stage=STAGE, asset='--left/--right')
            width, height = image.size
            require(width > 0 and height > 0, 'STEREO_IMAGE', 'Inputs must have nonempty dimensions.',
                    stage=STAGE, asset='--left/--right')
        left, right = images
        require(left.size == right.size, 'STEREO_IMAGE', 'Eye dimensions must match.',
                stage=STAGE, asset='--right')
        width, height = left.size
        require(width <= MAX_SIDE and height <= MAX_SIDE and width * height <= MAX_PIXELS,
                'STEREO_LIMIT', 'An input image exceeds the dimension or pixel limit.', stage=STAGE,
                asset='--left/--right', expected=MAX_PIXELS)
        output_size = ((width if half_size else width * 2, height) if mode == 'sbs' else
                       (width, height if half_size else height * 2) if mode == 'tb' else (width, height))
        total_pixels = 2 * width * height + output_size[0] * output_size[1]
        require(total_pixels <= camera3d_stereo_pack.MAX_TOTAL_PIXELS, 'STEREO_LIMIT',
                'Combined input and output pixels exceed the packing budget.', stage=STAGE,
                asset='--left/--right', expected=camera3d_stereo_pack.MAX_TOTAL_PIXELS, observed=total_pixels)
        # Force lazy PNG decoding only after every cheap header/stat check passes.
        left.load()
        right.load()
        result = camera3d_stereo_pack.pack(left, right, mode=mode, half=half_size, order=eye_order)
        parent = os.path.dirname(os.fspath(destination)) or '.'
        descriptor, stage = tempfile.mkstemp(prefix='.stereo-pack-', suffix='.png', dir=parent)
        os.close(descriptor)
        result.save(stage, format='PNG')
        atomic_publish._rename_no_replace(stage, destination)
        stage = None
        return dict(ok=True, mode=mode, width=result.width, height=result.height, format='PNG',
                    destination=os.path.basename(destination), network_calls=False)
    except RigError:
        raise
    except FileExistsError:
        raise RigError('STEREO_EXISTS', 'The destination already exists.', stage=STAGE,
                       asset='--destination') from None
    except Image.DecompressionBombError:
        raise RigError('STEREO_LIMIT', 'An input image exceeds the pixel limit.', stage=STAGE,
                       asset='--left/--right', expected=MAX_PIXELS) from None
    except (OSError, ValueError, RuntimeError, SyntaxError):
        raise RigError('STEREO_IMAGE', 'Cannot safely read or pack these images.', stage=STAGE,
                       asset='--left/--right') from None
    finally:
        if stage is not None:
            try:
                os.unlink(stage)
            except OSError:
                pass
        for image in images:
            image.close()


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
    pack = commands.add_parser('pack', help='Pack two RGB PNG eyes into a stereo PNG.')
    pack.add_argument('--left', required=True, help='Left eye PNG.')
    pack.add_argument('--right', required=True, help='Right eye PNG.')
    pack.add_argument('--mode', required=True, choices=('sbs', 'tb', 'anaglyph_dubois'))
    pack.add_argument('--destination', required=True, help='New PNG destination.')
    pack.add_argument('--half-size', action='store_true', help='Halve the SBS width or TB height.')
    pack.add_argument('--eye-order', choices=('left-first', 'right-first'), default='left-first',
                      help='Eye placement for SBS/TB layouts.')
    args = parser.parse_args(argv)
    try:
        result = (capabilities() if args.command == 'capabilities' else
                  validate_file(args.file, args.root) if args.command == 'validate' else
                  pack_images(args.left, args.right, args.mode, args.destination,
                              half_size=args.half_size, eye_order=args.eye_order))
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
