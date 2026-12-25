#!/usr/bin/env python3
"""Active ragdolls: let a limb react to a hit and return to its clip.

This file holds the active-ragdoll-config v1 contract and the command line; importing it
loads no numeric backend. The solver is physics_active_ragdoll_solver.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import sys
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import MAX_JSON_BYTES, RigError, atomic_json, decode_json, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'physics-active-ragdoll'
KIND = 'active-ragdoll-config'
SOLVERS = ('numpy', 'pybullet')
# work counts solver updates: one per bone and substep.
# keys is what fits in one clip file: a full-precision rotation key takes about 172 of its 32 MiB.
LIMITS = dict(bones=64, impulses=256, substeps=64, work=500_000, keys=190_000)


@lru_cache(maxsize=1)
def _schema():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(minimum, maximum):
        return dict(type='number', minimum=minimum, maximum=maximum)

    bone = obj(dict(bone=identifier, kp=number(0, 1e6), kd=number(0, 1e6), max_torque_nm=number(0, 1e6),
                    alpha=number(0, 1), mass_kg=number(1e-3, 1e4), radius_m=number(1e-3, 1e2)))
    impulse = obj(dict(id=identifier, bone=identifier, time_s=number(0, DEFAULT_LIMITS['duration']),
                       impulse_n_s=arr(number(-1e6, 1e6), 3, 3), along=number(0, 1)))
    fields = dict(schema_version={'const': 1}, kind={'const': KIND}, id=identifier, version=version,
                  substeps=dict(type='integer', minimum=1, maximum=LIMITS['substeps']),
                  gravity=arr(number(-1e3, 1e3), 3, 3), bones=arr(bone, 1, LIMITS['bones']),
                  impulses=arr(impulse, 0, LIMITS['impulses']))
    # The Model3D extension list: later work can attach payloads without a new version.
    document = obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch active ragdoll config v1',
            'description': 'Structural validation only; runtime checks unique names, paths and the rig.',
            '$defs': {'file': file}, **document}


def schemas():
    """A fresh Draft 2020-12 schema; callers cannot mutate the canonical definition."""
    return {KIND + '.schema.json': deepcopy(_schema())}


def _check(condition, code, message, asset=None, **details):
    require(condition, code, message, stage=STAGE, asset=asset, **details)


def _schema_check(value):
    try:
        from jsonschema import Draft202012Validator, validators
        schema = _schema()  # The shared Model3D file record can load Pillow.
    except ImportError as exc:
        raise RigError('RAGDOLL_DEPENDENCY', 'Install Pillow and requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 8.0 an integer, but range() does not accept it.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schema)
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('RAGDOLL_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', error.validator_value
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = [name for name in error.validator_value if name not in error.instance]
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    elif error.context or error.validator == 'pattern':
        expected = None  # A whole schema or a long expression would not help.
    raise RigError('RAGDOLL_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected if expected is None else {error.validator: expected})


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or a rig."""
    finite_json(value)
    _check(isinstance(value, dict) and value.get('kind') == KIND, 'RAGDOLL_KIND',
           'Expected a versioned active-ragdoll document.', expected=[KIND])
    _schema_check(value)
    for name, key in (('bones', 'bone'), ('impulses', 'id')):
        seen = set()
        for index, item in enumerate(value[name]):
            _check(item[key] not in seen, 'RAGDOLL_DUPLICATE', 'Names must be unique.', f'/{name}/{index}/{key}')
            seen.add(item[key])
    bones = {item['bone'] for item in value['bones']}
    for index, item in enumerate(value['impulses']):
        _check(item['bone'] in bones, 'RAGDOLL_IMPULSE', 'An impulse can only hit a bone listed in bones.',
               f'/impulses/{index}/bone')
    files, aliases = {}, {}
    for index, item in enumerate(value.get('extensions', [])):
        where, payload = f'/extensions/{index}/payload', item['payload']
        path = portable_name(payload['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
               'RAGDOLL_PATH', 'Paths must use Unicode NFC and must not case-collide.', where)
        _check(files.setdefault(path, payload) == payload, 'RAGDOLL_HASH_CONFLICT',
               'Conflicting records for the same path.', where)
    return value


def bake_active_ragdoll(rig, clip, config, **options):
    """Simulate the listed bones over one clip; see physics_active_ragdoll_solver."""
    try:
        from physics_active_ragdoll_solver import bake
    except ImportError:
        raise RigError('RAGDOLL_DEPENDENCY', 'Install Pillow and requirements-rig.txt to bake a clip.',
                       stage=STAGE) from None
    return bake(rig, clip, config, **options)


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=[KIND], limits=dict(LIMITS),
                solvers=list(SOLVERS),
                implemented=['strict-contract-validation', 'spring-damper-pose-tracking', 'torque-limits',
                             'joint-limits', 'impulses', 'clip-baking', 'pybullet-motors'],
                not_implemented=['falling-or-balancing-body', 'contact-with-ground-or-props', 'learned-controllers'],
                network_calls=False)


def load_document(path):
    try:
        with Path(path).open('rb') as stream:
            payload = stream.read(MAX_JSON_BYTES + 1)
    except (OSError, ValueError):  # The message holds the full path.
        raise RigError('RAGDOLL_IO', 'Cannot read the active-ragdoll document.', stage=STAGE) from None
    try:
        return validate_contract(decode_json(payload))  # Rejects anything over the shared limit.
    except RigError as exc:
        if exc.report['code'] != 'RIG_JSON_DUPLICATE':
            raise
        raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage=STAGE) from None


def validate_file(path):
    value = load_document(path)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, bones=len(value['bones']), impulses=len(value['impulses']),
                rig_checked=False, payloads_verified=False, network_calls=False)


def _load_rig(run):
    from rig_models import load_rig
    try:
        return load_rig(run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, RigError) and exc.report['code'] == 'RIG_DEPENDENCY':
            raise
        # Those messages can hold a local path or a name from the file.
        code = exc.report['code'] if isinstance(exc, RigError) else 'RAGDOLL_RIG'
        raise RigError(code, 'Cannot load this rig run.', stage=STAGE,
                       correction='Run rig.py status and rig.py validate on it for details.') from None


def bake_file(path, run, clip, destination, **options):
    """Bake one clip of a rig run into a new clip file; the run itself is not changed."""
    config, destination = load_document(path), Path(destination)
    try:
        taken = destination.exists() or destination.is_symlink()
    except (OSError, ValueError):
        raise RigError('RAGDOLL_IO', 'Cannot write the destination file.', stage=STAGE) from None
    _check(not taken, 'RAGDOLL_DESTINATION', 'The destination already exists. Choose a new file.')
    try:
        rig = _load_rig(run)
    except ImportError:
        raise RigError('RAGDOLL_DEPENDENCY', 'Install Pillow and requirements-rig.txt to bake a clip.',
                       stage=STAGE) from None
    result = bake_active_ragdoll(rig, clip, config, **options)
    try:
        atomic_json(destination, result['clip'])
    except (OSError, ValueError):
        raise RigError('RAGDOLL_IO', 'Cannot write the destination file.', stage=STAGE) from None
    return dict(ok=True, schema_version=1, clip=result['clip']['id'], **result['report'], network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Validate an active-ragdoll document or bake it onto a rig clip.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contract, its limits and what is not implemented.')
    validate = commands.add_parser('validate', help='Validate one active-ragdoll document without a rig.')
    bake = commands.add_parser('bake', help='Simulate the bones over one clip and write a new clip.')
    for command in (validate, bake):
        command.add_argument('--file', required=True, help='Active-ragdoll JSON document.')
    bake.add_argument('--run-dir', required=True, help='Rig run that holds the source clip.')
    bake.add_argument('--clip', required=True, help='ID of the source clip.')
    bake.add_argument('--destination', required=True, help='New clip JSON file.')
    bake.add_argument('--fps', type=int, help='Key rate (default: that of the source clip).')
    bake.add_argument('--id', help='ID of the new clip.')
    bake.add_argument('--solver', choices=SOLVERS, default='numpy',
                      help='The built-in solver, or joint motors in an optional PyBullet worker.')
    bake.add_argument('--python', help='Python interpreter that has PyBullet (default: this one).')
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            result = capabilities()
        elif args.command == 'validate':
            result = validate_file(args.file)
        else:
            result = bake_file(args.file, args.run_dir, args.clip, args.destination, fps=args.fps,
                               identifier=args.id, solver=args.solver, interpreter=args.python)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
