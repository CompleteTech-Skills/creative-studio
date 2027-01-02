"""Inspect PCB/harness capabilities and validate v1 specification documents."""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys

from harness_contracts import HARNESS, PCB, validate_contract, validate_pair
from rig_errors import RigError, decode_json, require

STAGE = 'harness'
MAX_RECORD_BYTES = 4 * 1024 * 1024


def capabilities():
    """Return deterministic contract discovery metadata without heavy imports."""
    return dict(
        schema_version=1,
        contracts=[PCB, HARNESS],
        commands=['capabilities', 'validate'],
        coordinate_system='canonical_world_m:+Y_up,+Z_forward',
        limits=dict(
            record_bytes=MAX_RECORD_BYTES,
            json_depth=64,
            awg_min=14,
            awg_max=30,
            slack_factor_min=1.0,
            bend_radius_min_od_multiple=4,
        ),
        implemented=[
            'contract-validation',
            'paired-board-pin-validation',
        ],
        not_implemented=[
            'geometry-generation',
            'cad-export',
            'physical-clearance-certification',
            'thermal-solver-cli',
            'router-cli',
        ],
        validation_dependency='jsonschema',
        optional_heavy_dependencies_required=False,
        network_calls=False,
    )


def _open_nonblocking(path, flags):
    return os.open(path, flags | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))


def _read_record(path, option):
    """Read one bounded regular JSON file without exposing local paths."""
    try:
        with open(os.fspath(path), 'rb', opener=_open_nonblocking) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise RigError('HARNESS_IO', 'Input must be a regular file.', stage=STAGE, asset=option)
            if info.st_size > MAX_RECORD_BYTES:
                raise RigError(
                    'HARNESS_LIMIT',
                    f'Input exceeds the {MAX_RECORD_BYTES}-byte limit.',
                    stage=STAGE,
                    asset=option,
                    expected=MAX_RECORD_BYTES,
                    observed=info.st_size,
                )
            payload = stream.read(MAX_RECORD_BYTES + 1)
    except RigError:
        raise
    except (OSError, ValueError):
        raise RigError('HARNESS_IO', 'Cannot read the input file.', stage=STAGE, asset=option) from None
    require(
        len(payload) <= MAX_RECORD_BYTES,
        'HARNESS_LIMIT',
        f'Input exceeds the {MAX_RECORD_BYTES}-byte limit.',
        stage=STAGE,
        asset=option,
        expected=MAX_RECORD_BYTES,
    )
    try:
        return decode_json(payload, max_bytes=MAX_RECORD_BYTES, strict_container_depth=True)
    except RigError as exc:
        code, message = exc.report['code'], exc.report['message']
        if code == 'RIG_JSON_DUPLICATE':
            message = 'An object repeats a field name.'
        elif code == 'RIG_LIMIT_JSON':
            code = 'HARNESS_LIMIT'
            message = f'Input exceeds the {MAX_RECORD_BYTES}-byte limit.'
        raise RigError(code, message, stage=STAGE, asset=option) from None


def validate_file(path, boards_path=None):
    """Validate a PCB assembly or wire harness document via harness_contracts."""
    doc = _read_record(path, '--file')
    if boards_path is not None:
        boards_doc = _read_record(boards_path, '--boards')
        validate_pair(boards_doc, doc)
        return dict(
            ok=True,
            schema_version=1,
            kind=doc['kind'],
            contract_valid=True,
            paired_validation=True,
            checks=dict(
                contract=True,
                board_references=True,
                connector_and_pin_references=True,
                unique_pin_assignments=True,
                geometry_built=False,
                physical_clearance_checked=False,
            ),
            counts=dict(
                boards=len(boards_doc['boards']),
                connectors=len(boards_doc['connectors']),
                heat_sinks=len(boards_doc['heat_sinks']),
                wires=len(doc['wires']),
            ),
            network_calls=False,
        )
    validate_contract(doc)
    is_pcb = doc['kind'] == PCB
    return dict(
        ok=True,
        schema_version=1,
        kind=doc['kind'],
        contract_valid=True,
        paired_validation=False,
        checks=dict(
            contract=True,
            board_references=is_pcb,
            connector_and_pin_references=False,
            unique_pin_assignments=False,
            geometry_built=False,
            physical_clearance_checked=False,
        ),
        counts=(
            dict(
                boards=len(doc['boards']),
                connectors=len(doc['connectors']),
                heat_sinks=len(doc['heat_sinks']),
            )
            if is_pcb
            else dict(wires=len(doc['wires']))
        ),
        network_calls=False,
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise RigError('HARNESS_USAGE', 'Invalid arguments. See --help for usage.', stage=STAGE) from None


def main(argv=None):
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List harness contracts, commands and limits.')
    validate = commands.add_parser('validate', help='Validate one PCB or wire-harness JSON document.')
    validate.add_argument('--file', required=True, help='PCB assembly or wire-harness JSON file.')
    validate.add_argument('--boards', help='Matching pcb-assembly-spec JSON file for paired wire-harness checks.')
    try:
        args = parser.parse_args(argv)
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.boards)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2, sort_keys=True, allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
