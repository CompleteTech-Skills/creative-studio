"""Describe the beat grid, 3D sound scene and soundscape contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from audio_spatial_contracts import (AIR_LOSS_DB_PER_M, AIR_REFERENCE_HZ, AMBISONIC_AXES, BEDS, HEAD_RADIUS_M, KINDS,
                                     LIMITS, NOISE_COLORS, OUTPUT_MODES, SAMPLE_FORMATS, SAMPLE_RATES, SNAP_POLICIES,
                                     SPEED_OF_SOUND_M_S, STAGE, TEMPO_SOURCES, VERSION, file_references,
                                     validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = 8 * 1024 * 1024


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS),
                sample_rates=list(SAMPLE_RATES), limits=dict(LIMITS, record_bytes=MAX_RECORD_BYTES),
                tempo_sources=list(TEMPO_SOURCES), snap_policies=list(SNAP_POLICIES),
                output_modes={name: list(channels) for name, channels in OUTPUT_MODES.items()},
                ambisonics=dict(order=1, channel_order='ACN', normalization='SN3D', axes=AMBISONIC_AXES),
                world_axes=dict(handedness='right', up='+Y', unit='meter'), listener_right='forward x up',
                constants=dict(speed_of_sound_m_s=SPEED_OF_SOUND_M_S, head_radius_m=HEAD_RADIUS_M,
                               air_reference_hz=AIR_REFERENCE_HZ, air_loss_db_per_m=AIR_LOSS_DB_PER_M),
                beds=list(BEDS), noise_colors=list(NOISE_COLORS), sample_formats=list(SAMPLE_FORMATS),
                implemented=['strict-contract-validation', 'hash-bound-file-verification'],
                not_implemented=['beat-detection', 'beat-snapping', 'spatial-mixing', 'soundscape-synthesis',
                                 'timeline-sheets', 'wav-content-checks'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'AUDIO_SPATIAL_IO'
        if isinstance(exc, RigError) and code.startswith('AUDIO_SPATIAL_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('AUDIO_SPATIAL_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'AUDIO_SPATIAL_LIMIT', 'The JSON record is too large.', stage=STAGE,
            asset=where, expected=MAX_RECORD_BYTES)
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _verify(root, value):
    """Check the size and SHA-256 of every file a valid record declares; return how many there are."""
    seen = set()
    for where, item in file_references(value):
        if item['path'] in seen:
            continue
        seen.add(item['path'])
        digest, remaining = hashlib.sha256(), item['bytes']
        with _open(root, item['path'], where) as (stream, info):
            require(info.st_size == remaining, 'AUDIO_SPATIAL_SIZE', 'File size does not match its declaration.',
                    stage=STAGE, asset=where, expected=remaining, observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == item['sha256'], 'AUDIO_SPATIAL_HASH',
                'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
    return len(seen)


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'AUDIO_SPATIAL_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files = _verify(root, value)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, files_verified=True, files=files, sound_checked=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Beat grid, 3D sound scene or soundscape JSON record.')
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
