#!/usr/bin/env python3
"""Report OpenUSD/VRM tool availability and validate interchange documents."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from interop_contracts import KINDS, VERSION, validate_document
from rig_errors import RigError, read_json

PACKAGES = {'usd-core': 'pxr', 'pygltflib': 'pygltflib', 'jsonschema': 'jsonschema'}
_MARKER = 'HATCH_INTEROP_USD='
_BLENDER_PROBE = f"import bpy; print('{_MARKER}' + str(int(bool(bpy.app.usd.supported))))"


def _package(distribution, module):
    """Locate a package without importing it."""
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None  # pxr can also come from a source build with no wheel metadata.
    spec = importlib.util.find_spec(module)
    # A leftover directory without package files also yields a specification, but no origin.
    installed = spec is not None and (spec.origin is not None or version is not None)
    return dict(installed=installed, version=version)


def _blender(probe, timeout):
    executable = os.environ.get('HATCH_BLENDER') or shutil.which('blender')
    if not executable or not Path(executable).is_file():
        return dict(installed=False, usd_support='unavailable')
    if not probe:
        return dict(installed=True, usd_support='untested')
    command = [executable, '--background', '--factory-startup', '--disable-autoexec',
               '--python-exit-code', '1', '--python-expr', _BLENDER_PROBE]
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return dict(installed=True, usd_support='probe-failed')
    values = [line[len(_MARKER):].strip() for line in result.stdout.splitlines() if line.startswith(_MARKER)]
    if result.returncode or values not in (['0'], ['1']):
        return dict(installed=True, usd_support='probe-failed')
    return dict(installed=True, usd_support='available' if values == ['1'] else 'unavailable')


def capabilities(*, probe_blender=False, timeout=60):
    tools = {name: _package(name, module) for name, module in PACKAGES.items()}
    tools['usdchecker'] = dict(installed=shutil.which('usdchecker') is not None)
    tools['blender'] = _blender(probe_blender, timeout)
    return dict(schema_version=1, implementation_version=VERSION, network_calls=False, discovery_only=not probe_blender, tools=tools,
                missing=sorted(name for name, tool in tools.items() if not tool['installed']),
                contracts=list(KINDS), implemented=['capability-discovery', 'document-validation'],
                not_implemented=['usd-export', 'usd-import', 'vrm-export', 'vrm-import'],
                note='An installed tool is not an executed or verified export. '
                     'Missing tools do not disable any existing 2D or 3D workflow.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    probe = commands.add_parser('capabilities', help='Report installed and missing tools; no network calls or package imports.')
    probe.add_argument('--probe-blender', action='store_true',
                       help='Start the local Blender once to learn whether its build includes USD.')
    validate = commands.add_parser('validate', help='Validate one USD, VRM or loss-report document.')
    validate.add_argument('--file', type=Path, required=True, metavar='MANIFEST')
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            result = capabilities(probe_blender=args.probe_blender)
        else:
            document = validate_document(read_json(args.file))
            result = dict(ok=True, schema_version=1, kind=document['kind'], id=document['id'],
                          version=document['version'], contract_valid=True, payloads_verified=False,
                          network_calls=False,
                          evidence_scope='document shape and local relationships only; '
                                         'referenced bones, meshes and files were not read')
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        report = exc.report if isinstance(exc, RigError) else dict(code='INTEROP_IO', message=str(exc))
        print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
