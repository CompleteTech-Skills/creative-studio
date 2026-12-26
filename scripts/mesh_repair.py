"""Describe the mesh repair contracts and validate their records (read-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from mesh_repair_contracts import KINDS, LIMITS, OPERATIONS, VERSION, file_references, validate_contract
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require


def capabilities():
    """Report what this version can do; no operation is available yet."""
    return dict(schema_version=1, implementation_version=VERSION, contracts=list(KINDS.values()),
                operations={name: dict(available=False) for name in OPERATIONS}, limits=dict(LIMITS),
                implemented=['strict-contract-validation', 'hash-bound-payload-verification'],
                not_implemented=['mesh-repair-execution'], network_calls=False)


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    directory = path.parent.resolve()
    root = Path(root).resolve() if root is not None else directory
    require(root.is_dir(), 'MESH_REPAIR_ROOT', 'Choose an existing project directory.', stage='mesh-repair')
    require(directory.is_relative_to(root), 'MESH_REPAIR_PATH', 'Record is outside the selected project root.',
            asset=path.name, stage='mesh-repair')
    with open_payload(root, (directory / path.name).relative_to(root).as_posix()) as (stream, _):
        # decode_json rejects anything over the shared limit.
        value = validate_contract(decode_json(stream.read(MAX_JSON_BYTES + 1)))
    files = {item['path']: item for item in file_references(value)}
    for name, record in files.items():
        digest, remaining = hashlib.sha256(), int(record['bytes'])
        with open_payload(root, name) as (stream, info):
            require(info.st_size == record['bytes'], 'MESH_REPAIR_SIZE', 'File size does not match its declaration.',
                    asset=name, stage='mesh-repair', expected=record['bytes'], observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == record['sha256'], 'MESH_REPAIR_HASH',
                'File content does not match its declared SHA-256.', asset=name, stage='mesh-repair')
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files),
                geometry_inspected=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report the contracts, limits and available operations.')
    validate = commands.add_parser('validate', help='Validate one mesh repair record and the files it declares.')
    validate.add_argument('--file', required=True, help='Mesh repair JSON document.')
    validate.add_argument('--root', help='Common root for every referenced path (default: record directory).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        print(json.dumps(dict(ok=False, error=dict(code='MESH_REPAIR_IO', message=str(exc))), indent=2),
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
