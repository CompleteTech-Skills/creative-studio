"""Describe the circuit board assembly and wire harness contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from harness_contracts import (AIRFLOWS, ASSEMBLY, AWG, BODY_SHAPES, COLORS, COMPONENT_TYPES, CONVENTIONS, DIRECTIONS,
                               FIRST_WIRE_SIDES, GUIDE_TYPES, HARNESS, KEY_SIDES, KINDS, LARGEST_WIRE_BEND, LIMITS,
                               MINIMUMS, MOUNTINGS, NUMBERINGS, OPENINGS, REACH_M, ROW_PLACES, RUN_BEND, SECTIONS,
                               SIDES, SOLDERMASKS, STAGE, UNIT_TOLERANCE, VERSION, WIRE_BEND, add_files, check_harness,
                               run_frames, taut_length_m, validate_contract, wire_lookup)
from rig_errors import RigError, decode_json, open_payload, require


def capabilities():
    """Report the contracts, names, wire table and conventions; nothing is imported, probed or started."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS), conventions=CONVENTIONS,
                limits=LIMITS, minimums=MINIMUMS,
                tolerances=dict(direction=UNIT_TOLERANCE, housing_to_board_m=REACH_M),
                bend_radius=dict(wire_diameters=[WIRE_BEND, LARGEST_WIRE_BEND], run_thicknesses=RUN_BEND),
                names=dict(sides=SIDES, soldermasks=SOLDERMASKS, component_types=COMPONENT_TYPES, mountings=MOUNTINGS,
                           body_shapes=BODY_SHAPES, airflows=AIRFLOWS, pin_numberings=NUMBERINGS,
                           second_rows=ROW_PLACES, key_sides=KEY_SIDES, guide_types=GUIDE_TYPES, openings=OPENINGS,
                           sections=SECTIONS, directions=DIRECTIONS, first_wire_sides=FIRST_WIRE_SIDES),
                wire_colors=COLORS, wire_table=[wire_lookup(awg) for awg in range(AWG[0], AWG[1] + 1)],
                implemented=['strict-contract-validation', 'hash-bound-file-verification',
                             'linked-record-verification', 'netlist', 'keepout-boxes', 'run-frames'],
                not_implemented=['cable-routing', 'clearance-check', 'overlap-check', 'board-builder',
                                 'thermal-estimate', 'nailboard-drawing', 'joint-flex-test'],
                network_calls=False)


@contextmanager
def _open(root, name, where):
    """Open one file under root; errors name its place in the record, never a file or folder."""
    try:
        with open_payload(root, name) as opened:
            yield opened
    except (OSError, RuntimeError, RigError) as exc:  # Before Python 3.13 a link loop is a RuntimeError.
        code = exc.report['code'] if isinstance(exc, RigError) else 'HARNESS_IO'
        if isinstance(exc, RigError) and code.startswith('HARNESS_'):
            raise
        # These messages can hold the name or an operating-system message with the full path.
        unsafe = code in ('HARNESS_IO', 'RIG_PATH', 'RIG_PAYLOAD_IO')
        raise RigError(code, 'Cannot safely open this file.' if unsafe else str(exc), asset=where,
                       stage=STAGE) from None


def _decode(payload, where):
    try:
        return decode_json(payload)
    except RigError as exc:
        # The shared message for a repeated key contains that key.
        message = ('An object repeats a field name.' if exc.report['code'] == 'RIG_JSON_DUPLICATE'
                   else exc.report['message'])
        raise RigError(exc.report['code'], message, stage=STAGE, asset=where) from None


def _read_record(folder, name):
    where, limit = '--file', LIMITS['record_bytes']
    with _open(folder, name, where) as (stream, _):
        payload = stream.read(limit + 1)
    require(len(payload) <= limit, 'HARNESS_LIMIT', 'The JSON record is too large.', stage=STAGE, asset=where,
            expected=limit)
    return _decode(payload, where)


@contextmanager
def _placed(where):
    """Put the place of a linked record in front of the places that errors in it name."""
    try:
        yield
    except RigError as exc:
        exc.report['asset'] = (where + (exc.report['asset'] or '')).rstrip('/')
        raise


def _linked_record(payload, where):
    """Return the valid harness or assembly record in a payload, or None for anything else."""
    try:
        value = json.loads(payload, parse_int=float)  # Python refuses to read very long whole numbers.
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get('kind') not in KINDS:
        return None
    value = _decode(payload, where)  # The strict reading refuses what the first one lets pass.
    with _placed(where):
        return validate_contract(value)


def _verify(root, value):
    """Check the exact bytes of every file that a valid record declares, and of every file that the harness and
    assembly records among them declare in turn. Then check each harness against its assemblies.

    Return the number of files, the number of linked records and the assemblies of value by their IDs.
    """
    files, records = {}, {}
    waiting, harnesses = add_files(files, value), [('', value)]
    for where, item in waiting:  # The list grows while linked records are found; each path is in it once.
        digest, remaining, payload = hashlib.sha256(), item['bytes'], []
        with _open(root, item['path'], where) as (stream, info):
            require(info.st_size == remaining, 'HARNESS_SIZE', 'File size does not match its declaration.', stage=STAGE,
                    asset=where, expected=remaining, observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
                if item['bytes'] <= LIMITS['record_bytes']:
                    payload.append(chunk)
        require(digest.hexdigest() == item['sha256'], 'HARNESS_HASH',
                'File content does not match its declared SHA-256.', stage=STAGE, asset=where)
        record = _linked_record(b''.join(payload), where)
        if record is not None:
            records[item['path'].casefold()] = record
            require(len(records) <= LIMITS['linked_records'], 'HARNESS_LIMIT', 'Too many records are linked.',
                    stage=STAGE, asset=where, expected=LIMITS['linked_records'])
            harnesses.append((where, record))
            waiting += add_files(files, record, where)
    linked = []
    for where, harness in harnesses:
        found = {}
        for index, item in enumerate(harness.get('assemblies', [])):
            found[item['id']] = record = records.get(item['assembly']['path'].casefold())
            require(record is not None and record['kind'] == ASSEMBLY, 'HARNESS_LINK',
                    'This file is not a pcb-assembly-spec.', stage=STAGE, asset=f'{where}/assemblies/{index}/assembly')
        if harness['kind'] == HARNESS:
            with _placed(where):
                check_harness(harness, found)
        linked.append(found)
    return len(files), len(records), linked[0]


def _folder(path, option):
    """Resolve an existing folder; the error names the option, never the path."""
    try:
        folder = Path(os.path.realpath(path))
        found = os.path.isdir(folder)
    except (OSError, ValueError):  # Windows may refuse an over-long name here, and no system takes a null byte.
        found = False
    require(found, 'HARNESS_IO', option + ' is not an existing folder.', stage=STAGE)
    return folder


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    folder = _folder(path.parent, 'The folder of --file')
    root = folder if root is None else _folder(root, '--root')
    value = validate_contract(_read_record(folder, path.name))
    files, linked, assemblies = _verify(root, value)
    result = dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                  contract_valid=True, files_verified=True, files=files, linked_records=linked,
                  other_payloads_followed=False, overlaps_checked=False, network_calls=False)
    if value['kind'] == HARNESS:
        lengths = {run['id']: round(taut_length_m(run_frames(value, assemblies, run)), 6) for run in value['runs']}
        result.update(wires=sum(len(run['wires']) for run in value['runs']), taut_lengths_m=lengths, routed=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List the contracts, allowed names, limits, wire table and conventions.')
    validate = commands.add_parser('validate', help='Validate one record and the files it declares.')
    validate.add_argument('--file', required=True, help='Circuit board assembly or wire harness JSON record.')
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
