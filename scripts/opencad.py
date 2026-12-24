"""Discover optional CAD tools and validate OpenCAD records (read-only)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

from opencad_contracts import KINDS, LIMITS, VERSION, file_references, validate_contract
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require

# Executable names differ by platform and package; any match counts as available.
EXECUTABLES = {'openscad': ('openscad',), 'freecadcmd': ('freecadcmd', 'FreeCADCmd'), 'blender': ('blender',)}
# Import name -> distributions that provide it.
PACKAGES = {'cadquery': ('cadquery',), 'build123d': ('build123d',),
            'OCP': ('cadquery-ocp', 'cadquery-ocp-novtk'), 'manifold3d': ('manifold3d',), 'trimesh': ('trimesh',)}


def _version(distributions):
    for name in distributions:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return None


def capabilities():
    """Report what can be found, without importing a package or starting a tool."""
    # Report no path: installation directories can identify a user.
    executables = {tool: dict(available=any(shutil.which(name) for name in names))
                   for tool, names in EXECUTABLES.items()}
    configured = os.environ.get('HATCH_BLENDER')
    if configured:
        # As in rig_blender.find_blender: a file path, never a name to look up.
        executables['blender'] = dict(available=Path(configured).is_file())
    packages = {}
    for name, distributions in PACKAGES.items():
        specification, version = importlib.util.find_spec(name), _version(distributions)
        # A leftover directory without package files also yields a specification, but no origin.
        installed = specification is not None and (specification.origin is not None or version is not None)
        packages[name] = dict(installed=installed, version=version)
    return dict(schema_version=1, implementation_version=VERSION, discovery_only=True,
                executables=executables, packages=packages, limits=LIMITS, contracts=list(KINDS.values()),
                implemented=['strict-contract-validation', 'hash-bound-payload-verification',
                             'optional-tool-discovery'],
                not_implemented=['openscad-execution', 'brep-import', 'recipe-execution', 'freecad-execution',
                                 'manifold-analysis', 'mesh-boolean-repair', 'tolerance-analysis',
                                 'blender-roundtrip', 'provenance-packaging'],
                network_calls=False)


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    directory = path.parent.resolve()
    root = Path(root).resolve() if root is not None else directory
    require(root.is_dir(), 'OPENCAD_ROOT', 'Choose an existing project directory.', stage='opencad')
    require(directory.is_relative_to(root), 'OPENCAD_PATH', 'Manifest is outside the selected project root.',
            asset=path.name, stage='opencad')
    with open_payload(root, (directory / path.name).relative_to(root).as_posix()) as (stream, _):
        # decode_json rejects anything over the shared limit.
        value = validate_contract(decode_json(stream.read(MAX_JSON_BYTES + 1)))
    files = {item['path']: item for item in file_references(value)}
    for name, record in files.items():
        digest, remaining = hashlib.sha256(), int(record['bytes'])
        with open_payload(root, name) as (stream, info):
            require(info.st_size == record['bytes'], 'OPENCAD_SIZE', 'File size does not match its declaration.',
                    asset=name, stage='opencad', expected=record['bytes'], observed=info.st_size)
            # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
            while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                remaining -= len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == record['sha256'], 'OPENCAD_HASH',
                'File content does not match its declared SHA-256.', asset=name, stage='opencad')
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files),
                geometry_inspected=False, network_calls=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='Report optional CAD tools without importing or running them.')
    validate = commands.add_parser('validate', help='Validate one OpenCAD record and the files it declares.')
    validate.add_argument('--file', required=True, help='OpenCAD JSON document.')
    validate.add_argument('--root', help='Common root for every referenced path (default: manifest directory).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        print(json.dumps(dict(ok=False, error=dict(code='OPENCAD_IO', message=str(exc))), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
