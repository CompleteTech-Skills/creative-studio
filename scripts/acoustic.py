"""Describe the acoustic material, room and room impulse response contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from acoustic_contracts import (AcousticJsonFloat, BANDS_HZ, BINAURAL_CLEARANCE_M, CLEARANCE_M, CONVENTIONS,
                                GEOMETRIES, HEAD_RADIUS_M, IMPULSE, KINDS, LIMITS, LINKS, OUTPUT_MODES, ROOM,
                                SAMPLE_FORMATS, SAMPLE_RATES, SMALLEST_SIDE_M, SPEED_OF_SOUND_M_S, STAGE, SURFACES,
                                VERSION, check_file_budget, check_impulse, check_room, declare_file, file_references,
                                standard_materials, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = LIMITS['record_bytes']


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                bands_hz=list(BANDS_HZ), standard_materials=[item['id'] for item in standard_materials()['materials']],
                geometries=list(GEOMETRIES), surfaces=list(SURFACES), sample_rates=list(SAMPLE_RATES),
                sample_formats=list(SAMPLE_FORMATS),
                output_modes={name: list(channels) for name, channels in OUTPUT_MODES.items()},
                constants=dict(speed_of_sound_m_s=SPEED_OF_SOUND_M_S, head_radius_m=HEAD_RADIUS_M), limits=LIMITS,
                minimums=dict(side_m=SMALLEST_SIDE_M, clearance_m=CLEARANCE_M,
                              binaural_source_distance_m=BINAURAL_CLEARANCE_M),
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'linked-record-checks',
                             'standard-materials', 'air-attenuation', 'sabine-eyring-prediction'],
                not_implemented=['image-sources', 'ray-tracing', 'convolution', 'decay-measurement', 'scene-extraction',
                                 'wav-inspection'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'ACOUSTIC_IO'
        if isinstance(exc, RigError) and code.startswith('ACOUSTIC_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('ACOUSTIC_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _decode(payload, where):
    try:
        return decode_json(payload, parse_float=AcousticJsonFloat)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'ACOUSTIC_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    return _decode(payload, where)


def _verify_file(root, item, where, keep=False):
    """Check the exact bytes of one declared file; return them if keep is set."""
    digest, remaining, kept = hashlib.sha256(), item['bytes'], []
    with _open(root, item['path'], where) as (stream, info):
        require(info.st_size == remaining, 'ACOUSTIC_SIZE', 'File size does not match its declaration.', stage=STAGE,
                asset=where, expected=remaining, observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            if keep:
                kept.append(chunk)
    require(remaining == 0, 'ACOUSTIC_SIZE', 'File ended before its declared size.', stage=STAGE, asset=where,
            expected=item['bytes'], observed=item['bytes'] - remaining)
    require(digest.hexdigest() == item['sha256'], 'ACOUSTIC_HASH', 'File content does not match its declared SHA-256.',
            stage=STAGE, asset=where)
    return b''.join(kept)


@contextmanager
def _inside(where):
    """Put the place of a linked record in front of the place inside it."""
    try:
        yield
    except RigError as exc:
        report = exc.report
        raise RigError(report['code'], report['message'], stage=STAGE, asset=f"{where}#{report['asset'] or ''}",
                       expected=report['expected'], observed=report['observed']) from None


def _read_chain(root, value, files, checked, prefix=''):
    """Read the bounded record links and collect all declarations before hashing payloads."""
    field, linked_kind = LINKS.get(value['kind'], (None, None))
    chain = [value]
    for asset, item in file_references(value):
        where = prefix + asset
        key = declare_file(files, item, where)
        if asset == f'/{field}':
            payload = _verify_file(root, item, where, keep=True)
            checked.add(key)
            linked = _decode(payload, where)
            require(isinstance(linked, dict) and linked.get('kind') == linked_kind, 'ACOUSTIC_KIND',
                    'This file holds another kind of record.', stage=STAGE, asset=where, expected=linked_kind)
            with _inside(where):
                linked = validate_contract(linked)
            chain.extend(_read_chain(root, linked, files, checked, where + '#'))
    return chain


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'ACOUSTIC_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record, the records it links to and the exact bytes of every file they declare under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files, checked = {}, set()
    chain = _read_chain(root, value, files, checked)
    check_file_budget(files)
    for key, (where, item) in files.items():
        if key not in checked:
            _verify_file(root, item, where)
    if value['kind'] == IMPULSE:
        with _inside('/room'):
            check_room(*chain[1:])
        check_impulse(*chain)
    result = dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                  contract_valid=True, files_verified=True, files=len(files), sound_checked=False,
                  network_calls=False)
    if value['kind'] == ROOM:
        result['predicted_rt60'] = check_room(*chain)
    return result


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse diagnostics can interpolate untrusted option values and paths.
        raise RigError('ACOUSTIC_USAGE', 'Invalid arguments. Use --help for command usage.', stage=STAGE)


def main(argv=None):
    parser = _ArgumentParser(prog='acoustic.py', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Material table, room or room impulse response JSON record.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
    try:
        args = parser.parse_args(argv)
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
