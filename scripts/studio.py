#!/usr/bin/env python3
"""Dispatch to Creative Studio's existing command line tools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


_SCRIPTS = Path(__file__).resolve().parent
_COMMANDS = {
    '2d': ('hatch.py', ['requirements-delivery.txt']),
    'production': ('production.py', ['requirements-delivery.txt', 'requirements-rig.txt']),
    'rig': ('rig.py', ['requirements-rig.txt']),
    'model3d': ('model3d.py', ['requirements-rig-test.txt']),
    'interop': ('interop.py', ['requirements-rig-test.txt', 'Khronos glTF Validator (optional)']),
    'doctor': ('studio_doctor.py', ['requirements-rig-test.txt']),
    'cad': ('opencad.py', ['cadquery or build123d (optional)']),
    'geonodes': ('geonodes.py', ['Blender (optional)']),
    'bridge': ('bridge_2d3d.py', ['requirements-rig-test.txt']),
    'diff': ('studio_diff.py', ['requirements-rig.txt']),
    'build': ('studio_build.py', ['requirements-rig.txt']),
}

_PROJECT_OPTIONS = {
    'diff': ['--old OLD', '--new NEW', '[--json]'],
    'build': ['--file PROJECT', '[--target NAME]', '[--jobs 1..64]', '--dry-run'],
}


def _capabilities():
    commands = {}
    for name, (filename, dependencies) in _COMMANDS.items():
        path = _SCRIPTS / filename
        available = path.is_file()
        entry = {
            'available': available,
            'script': filename,
            'dependencies': dependencies,
        }
        if name in _PROJECT_OPTIONS:
            entry['supported_options'] = _PROJECT_OPTIONS[name]
            entry['execution'] = ('dry-run planning only; execution is unavailable until a runner exists'
                                  if name == 'build' else 'read-only comparison')
        if not available:
            entry['reason'] = 'entry point is not present in this installation'
        commands[name] = entry
    return {'schema_version': 1, 'commands': commands}


def _parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=('Project commands: diff --old OLD --new NEW [--json]; '
                'build --file PROJECT [--target NAME] [--jobs N] --dry-run. '
                'Build execution is unavailable until a runner exists; only planning is available.'))
    parser.add_argument('command', choices=(*_COMMANDS, 'capabilities'))
    return parser


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in _COMMANDS:
        command = args[0]
        filename = _COMMANDS[command][0]
        script = _SCRIPTS / filename
        if not script.is_file():
            print(f"studio: command '{command}' is unavailable: {filename} was not found", file=sys.stderr)
            return 127
        if command == 'build' and '--dry-run' not in args[1:] and not any(
                option in args[1:] for option in ('-h', '--help')):
            print('studio build: execution is unavailable until a runner exists; only --dry-run planning is available',
                  file=sys.stderr)
            return 2
        completed = subprocess.run([sys.executable, str(script), *args[1:]], check=False)
        return completed.returncode

    parser = _parser()
    if not args or args[0] in ('-h', '--help'):
        parser.print_help()
        return 0
    namespace, forwarded = parser.parse_known_args(args)
    if namespace.command == 'capabilities':
        if forwarded:
            parser.error('capabilities does not accept arguments')
        print(json.dumps(_capabilities(), indent=2, sort_keys=True))
        return 0

    parser.error(f"unexpected command: {namespace.command}")


if __name__ == '__main__':
    raise SystemExit(main())
