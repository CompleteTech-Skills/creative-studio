"""Describe the MIDI sequence, synth patch and arrangement contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from midi_contracts import (A4, ARRANGEMENT, BEAT_GRID, CONVENTIONS, DENOMINATORS, DRUM_SOUNDS, ENDINGS, ENGINES,
                            KINDS, LIMITS, MIDDLE_C, OUTPUT_MODES, SAMPLE_FORMATS, SAMPLE_RATES, SCALES, SEQUENCE,
                            STAGE, STOLEN_VOICE_FADE_S, TONICS, VERSION, WAVEFORMS, Clock, MidiFloat, check_arrangement,
                            file_references, validate_contract)
from rig_errors import RigError, decode_json, open_payload, require

MAX_RECORD_BYTES = LIMITS['record_bytes']


def capabilities():
    """Report the contracts, names and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=LIMITS, denominators=list(DENOMINATORS), tonics=list(TONICS),
                scales={name: list(steps) for name, (steps, _) in SCALES.items()}, engines=list(ENGINES),
                waveforms=list(WAVEFORMS), drum_sounds=list(DRUM_SOUNDS), sample_rates=list(SAMPLE_RATES),
                sample_formats=list(SAMPLE_FORMATS),
                constants=dict(middle_c=MIDDLE_C, a4=A4, stolen_voice_fade_s=STOLEN_VOICE_FADE_S),
                output_modes={name: list(channels) for name, channels in OUTPUT_MODES.items()}, endings=list(ENDINGS),
                implemented=['strict-contract-validation', 'hash-bound-file-verification', 'linked-record-checks',
                             'tick-to-time-conversion', 'sound-length-prediction',
                             'piano-roll-svg-python', 'piano-roll-png-pillow-python'],
                not_implemented=['midi-file-reading', 'midi-file-writing', 'quantizing', 'synthesis', 'composition',
                                 'piano-roll-cli', 'beat-grid-checks'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'MIDI_IO'
        if isinstance(exc, RigError) and code.startswith('MIDI_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('MIDI_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _decode(payload, where):
    try:
        return decode_json(payload, parse_float=MidiFloat)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _read_record(folder, name):
    where = '--file'
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(MAX_RECORD_BYTES + 1)
    require(len(payload) <= MAX_RECORD_BYTES, 'MIDI_LIMIT', 'The JSON record is too large.', stage=STAGE, asset=where,
            expected=MAX_RECORD_BYTES)
    return _decode(payload, where)


def _verify_file(root, item, where, keep=False):
    """Check the exact bytes of one declared file; return them if keep is set."""
    digest, remaining, kept = hashlib.sha256(), item['bytes'], []
    with _open(root, item['path'], where) as (stream, info):
        require(info.st_size == remaining, 'MIDI_SIZE', 'File size does not match its declaration.', stage=STAGE,
                asset=where, expected=remaining, observed=info.st_size)
        # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
        while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
            remaining -= len(chunk)
            digest.update(chunk)
            if keep:
                kept.append(chunk)
    require(digest.hexdigest() == item['sha256'], 'MIDI_HASH', 'File content does not match its declared SHA-256.',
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


def _verify(root, value, files, records):
    """Check every file of a valid record and of the records it links to; return the linked records by place."""
    linked = {}
    for where, item, kind in file_references(value):
        key = item['path'].casefold()
        known = key in files
        require(files.setdefault(key, item) == item, 'MIDI_PATH', 'Two records disagree about one file, or their '
                'paths differ only in case.', stage=STAGE, asset=where)
        total = sum(entry['bytes'] for entry in files.values())
        require(total <= LIMITS['total_bytes'], 'MIDI_LIMIT', 'The files of all linked records are too large '
                'together.', stage=STAGE, asset=where, expected=LIMITS['total_bytes'], observed=total)
        if kind is None:
            if not known:
                _verify_file(root, item, where)
            continue
        # Parts can share a patch, so each record is read and checked once.
        if key not in records:
            record = _decode(_verify_file(root, item, where, True), where)
            found = record.get('kind') if isinstance(record, dict) else None
            if found == kind != BEAT_GRID:
                with _inside(where):
                    _verify(root, validate_contract(record), files, records)
            records[key] = found, record
        found, linked[where] = records[key]
        require(found == kind, 'MIDI_KIND', 'This file holds another kind of record.', stage=STAGE, asset=where,
                expected=kind)
    return linked


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'MIDI_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record, the records it links to and the exact bytes of every file they declare under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value, files, records = validate_contract(_read_record(folder, path.name)), {}, {}
    linked = _verify(root, value, files, records)
    validated = sum(kind in KINDS for kind, _ in records.values())
    result = dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                  contract_valid=True, files_verified=True, files=len(files),
                  files_only_hashed=len(files) - validated, network_calls=False)
    if value['kind'] == SEQUENCE:
        result.update(duration_s=Clock(value).seconds(value['length_ticks']),
                      notes=sum(len(track['notes']) for track in value['tracks']))
    elif value['kind'] == ARRANGEMENT:
        patches = [linked[f'/parts/{index}/patch'] for index in range(len(value['parts']))]
        result.update(check_arrangement(value, linked['/sequence'], patches))
    return result


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes rejected arguments and paths in its diagnostic.
        raise RigError('MIDI_ARGUMENTS', 'Invalid or missing arguments. See --help.', stage=STAGE)


def main(argv=None):
    parser = _ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='MIDI sequence, synth patch or score arrangement JSON record.')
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
