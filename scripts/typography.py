"""Describe the lettering layout, 3D letter and sign contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from rig_errors import RigError, decode_json, open_payload, require
from typography_caps import MAX_POINTS as MAX_CAP_POINTS
from typography_contracts import (ALIGNMENTS, BEVEL_PROFILES, BUILTIN_FONT, CONVENTIONS, CURVES, EMBLEM_MODES,
                                  FONT_SIGNATURES, FONT_SUFFIXES, GLYPH_FITS, KINDS, LAYOUT, LIMITS,
                                  MIN_RESIDUAL_WALL_M, MIN_STROKE_M, PLATE_SHAPES, SCREW_HOLES_M, STAGE,
                                  TEXT_ANCHORS, VERSION, file_references, validate_contract)

MAX_RECORD_BYTES = 1024 * 1024


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES, cap_points=MAX_CAP_POINTS),
                minimums=dict(residual_wall_thickness_m=MIN_RESIDUAL_WALL_M, stroke_width_m=MIN_STROKE_M),
                fonts=dict(builtin=[BUILTIN_FONT], file_suffixes=list(FONT_SUFFIXES)),
                alignments=list(ALIGNMENTS), curves=list(CURVES), glyph_fits=list(GLYPH_FITS),
                bevel_profiles=list(BEVEL_PROFILES), plate_shapes=list(PLATE_SHAPES), emblem_modes=list(EMBLEM_MODES),
                text_anchors=list(TEXT_ANCHORS), screw_hole_diameters_m=SCREW_HOLES_M,
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'bevel-steps',
                             'planar-cap-triangulation', 'builtin-planar-glyph-layout'],
                not_implemented=['font-reading', 'file-font-layout', 'bent-glyph-placement', 'letter-meshes', 'sign-geometry',
                                 'title-animation'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'TYPOGRAPHY_IO'
        if code.startswith('TYPOGRAPHY_') and isinstance(exc, RigError):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('TYPOGRAPHY_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'TYPOGRAPHY_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _checked(root, item, where):
    """Yield the bytes of a declared file in pieces, then check its SHA-256."""
    digest, remaining = hashlib.sha256(), item['bytes']
    with _open(root, item['path'], where) as (stream, info):
        require(info.st_size == remaining, 'TYPOGRAPHY_SIZE', 'File size does not match its declaration.',
                stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            yield chunk
    require(digest.hexdigest() == item['sha256'], 'TYPOGRAPHY_HASH',
            'File content does not match its declared SHA-256.', stage=STAGE, asset=where)


def read_font(value, root):
    """Return the exact font bytes that a valid layout record declares, or None for the built-in font.

    Only the first bytes are checked, so a font reader still has to expect a damaged file.
    """
    item, where = value['font']['file'], '/font/file'
    if item is None:
        return None
    payload = b''.join(_checked(_folder(root, 'The asset root'), item, where))
    require(payload.startswith(FONT_SIGNATURES), 'TYPOGRAPHY_FONT', 'This is not a single TrueType or OpenType font.',
            stage=STAGE, asset=where)
    return payload


def _verify(root, value):
    """Check the exact bytes of every file a valid record declares; return how many there are."""
    seen = set()
    if value['kind'] == LAYOUT and read_font(value, root) is not None:
        seen.add(value['font']['file']['path'])
    for where, item in file_references(value):
        if item['path'] not in seen:
            seen.add(item['path'])
            for _ in _checked(root, item, where):
                pass
    return len(seen)


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'TYPOGRAPHY_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = _verify(root, value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=True, files=files, glyphs_checked=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Lettering layout, 3D letter preset or sign JSON record.')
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
