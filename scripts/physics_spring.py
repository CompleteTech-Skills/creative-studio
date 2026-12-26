#!/usr/bin/env python3
"""Validate a spring-chain document or bake it onto one clip of a rig run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from physics_spring_contracts import KIND, LIMITS, OUTPUTS, STAGE, VERSION, validate_contract
from rig_errors import MAX_JSON_BYTES, RigError, atomic_json, decode_json, require


def capabilities():
    return dict(schema_version=1, implementation_version=VERSION, contracts=[KIND], limits=dict(LIMITS),
                outputs=list(OUTPUTS), collider_shapes=['sphere', 'capsule'],
                implemented=['strict-contract-validation', 'spring-chain-bake', 'loop-warm-up', 'loop-seam-blend'],
                not_implemented=['wind', 'chain-to-chain-collision', 'cloth', 'mesh-collision'],
                network_calls=False)


def load_document(path):
    try:
        with Path(path).open('rb') as stream:
            payload = stream.read(MAX_JSON_BYTES + 1)
    except OSError:  # Its message holds the full path.
        raise RigError('SPRING_IO', 'Cannot read the spring-chain document.', stage=STAGE) from None
    try:
        return validate_contract(decode_json(payload))  # Rejects anything over the shared limit.
    except RigError as exc:
        if exc.report['code'] != 'RIG_JSON_DUPLICATE':
            raise
        raise RigError('RIG_JSON_DUPLICATE', 'A JSON object repeats a key.', stage=STAGE) from None


def validate_file(path):
    value = load_document(path)
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, chains=len(value['chains']), colliders=len(value['colliders']),
                rig_checked=False, payloads_verified=False, network_calls=False)


def _load_rig(run):
    from rig_models import load_rig
    try:
        return load_rig(run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, RigError) and exc.report['code'] == 'RIG_DEPENDENCY':
            raise
        # Those messages can hold a local path or a name from the file.
        code = exc.report['code'] if isinstance(exc, RigError) else 'SPRING_RIG'
        raise RigError(code, 'Cannot load this rig run.', stage=STAGE,
                       correction='Run rig.py status and rig.py validate on it for details.') from None


def bake_file(path, run, clip, destination, *, fps=None, output='baked', identifier=None):
    """Bake one clip of a rig run into a new clip file; the run itself is not changed."""
    config, destination = load_document(path), Path(destination)
    try:
        taken = destination.exists() or destination.is_symlink()
    except OSError:
        raise RigError('SPRING_IO', 'Cannot write the destination file.', stage=STAGE) from None
    require(not taken, 'SPRING_DESTINATION', 'The destination already exists. Choose a new file.', stage=STAGE)
    try:
        from physics_spring_chain import bake_spring_chains
        result = bake_spring_chains(_load_rig(run), clip, config, fps=fps, output=output, identifier=identifier)
    except ImportError:
        raise RigError('SPRING_DEPENDENCY', 'Install Pillow and requirements-rig.txt to bake a clip.',
                       stage=STAGE) from None
    try:
        atomic_json(destination, result['clip'])
    except OSError:
        raise RigError('SPRING_IO', 'Cannot write the destination file.', stage=STAGE) from None
    return dict(ok=True, schema_version=1, clip=result['clip']['id'], **result['report'], network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contract, its limits and what is not implemented.')
    validate = commands.add_parser('validate', help='Validate one spring-chain document without a rig.')
    bake = commands.add_parser('bake', help='Simulate the chains over one clip and write a new clip.')
    for command in (validate, bake):
        command.add_argument('--file', required=True, help='Spring-chain JSON document.')
    bake.add_argument('--run-dir', required=True, help='Rig run that holds the source clip.')
    bake.add_argument('--clip', required=True, help='ID of the source clip.')
    bake.add_argument('--destination', required=True, help='New clip JSON file.')
    bake.add_argument('--output', choices=OUTPUTS, default='baked',
                      help='The whole clip, or only the chain motion for additive blending.')
    bake.add_argument('--fps', type=int, help='Key rate (default: that of the source clip).')
    bake.add_argument('--id', help='ID of the new clip.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            result = capabilities()
        elif args.command == 'validate':
            result = validate_file(args.file)
        else:
            result = bake_file(args.file, args.run_dir, args.clip, args.destination, fps=args.fps,
                               output=args.output, identifier=args.id)
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
