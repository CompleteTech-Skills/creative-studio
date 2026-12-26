"""Discover optional robotics simulators and validate robotics records (read-only)."""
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

from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, portable_name, require
from robotics_sim_contracts import (ANNOTATIONS, CAMERA_AXES, CONTROL_MODES, INERTIA_CONVENTION, JOINT_UNITS, KINDS,
                                    LIMITS, MODALITIES, VERSION, file_references, validate_contract)

PACKAGES = ('mujoco', 'pybullet')
# Shared readers put a repeated key, a file name or a local path in these messages.
PRIVATE_MESSAGES = {'RIG_JSON_DUPLICATE': 'An object repeats a field name.',
                    'RIG_PAYLOAD_IO': 'The file cannot be read.'}


def capabilities():
    """Report what can be found, without importing a package or starting a tool."""
    configured = os.environ.get('HATCH_BLENDER')
    # As in rig_blender.find_blender: a file path, never a name to look up.
    blender = Path(configured).is_file() if configured else shutil.which('blender') is not None
    packages = {}
    for name in PACKAGES:
        specification = importlib.util.find_spec(name)
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        # A leftover directory without package files also yields a specification, but no origin.
        installed = specification is not None and (specification.origin is not None or version is not None)
        packages[name] = dict(installed=installed, version=version)
    return dict(schema_version=1, implementation_version=VERSION, discovery_only=True,
                executables=dict(blender=dict(available=blender)), packages=packages, limits=LIMITS,
                contracts=list(KINDS), control_modes=list(CONTROL_MODES), joint_units=JOINT_UNITS,
                inertia_convention=INERTIA_CONVENTION, modalities=list(MODALITIES), annotations=ANNOTATIONS,
                camera_axes=CAMERA_AXES,
                implemented=['strict-contract-validation', 'hash-bound-payload-verification',
                             'optional-tool-discovery'],
                not_implemented=['mjcf-export', 'mjcf-import', 'sdf-export', 'actuator-compilation',
                                 'dataset-rendering', 'domain-randomization', 'model-verification'],
                network_calls=False)


def _open(root, name):
    try:
        portable_name(name)
    except RigError:
        # A path written for another system can be one single name here.
        raise RigError('ROBOTICS_PATH', 'Give --file a path to a file with a portable name.',
                       stage='robotics-sim') from None
    return open_payload(root, name)


def validate_file(path, root=None):
    """Validate one record and the exact bytes of every file it declares under root."""
    path = Path(path)
    # realpath() leaves a link loop unresolved, so is_dir() refuses it; Path.resolve() may raise.
    folder = Path(os.path.realpath(path.parent))
    root = folder if root is None else Path(os.path.realpath(root))
    for directory, option in ((root, '--root'), (folder, 'The folder of --file')):
        require(directory.is_dir(), 'ROBOTICS_FOLDER', option + ' is not an existing folder.', stage='robotics-sim')
    require(not path.is_symlink(), 'RIG_SYMLINK', '--file is a symbolic link.', stage='robotics-sim')
    with _open(folder, path.name) as (stream, _):
        payload = stream.read(MAX_JSON_BYTES + 1)
    # decode_json rejects NaN and Infinity, numbers that overflow to infinity, and duplicate keys.
    value = validate_contract(decode_json(payload))
    files = {item['path']: (where, item) for where, item in file_references(value)}
    for name, (where, record) in files.items():
        digest, remaining = hashlib.sha256(), record['bytes']
        try:
            with _open(root, name) as (stream, info):
                require(info.st_size == remaining, 'ROBOTICS_SIZE', 'File size does not match its declaration.',
                        stage='robotics-sim', expected=remaining, observed=info.st_size)
                # Stop at the declared size; open_payload then rejects a file that grew meanwhile.
                while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                    remaining -= len(chunk)
                    digest.update(chunk)
            require(digest.hexdigest() == record['sha256'], 'ROBOTICS_HASH',
                    'File content does not match its declared SHA-256.', stage='robotics-sim')
        except RigError as exc:
            exc.report['asset'] = where
            raise
        except RuntimeError:
            # Before Python 3.13, Path.resolve() reports a link loop this way.
            raise RigError('RIG_SYMLINK', 'The path contains a link loop.', stage='robotics-sim',
                           asset=where) from None
    return dict(ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                contract_valid=True, payloads_verified=True, files=len(files), model_simulated=False,
                network_calls=False)


def _report(exc):
    if not isinstance(exc, RigError):
        # str(exc) of an OSError contains the path.
        return dict(code='ROBOTICS_IO', message='Cannot read the file: ' + (exc.strerror or 'unknown error'))
    return dict(exc.report, message=PRIVATE_MESSAGES.get(exc.report['code'], exc.report['message']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities', help='List contracts and units, and find optional simulators without '
                        'importing or running them.')
    validate = commands.add_parser('validate', help='Validate one robotics record and the files it declares.')
    validate.add_argument('--file', required=True, help='Robotics JSON document.')
    validate.add_argument('--root', help='Folder that every referenced path starts from (default: folder of --file).')
    args = parser.parse_args(argv)
    try:
        result = capabilities() if args.command == 'capabilities' else validate_file(args.file, args.root)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        print(json.dumps(dict(ok=False, error=_report(exc)), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
