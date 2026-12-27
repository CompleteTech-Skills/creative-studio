"""Offline dependency discovery; this does not validate a production workflow."""
import argparse
import importlib.metadata
import json
import re
import shutil
import subprocess

import rig_doctor


_EXTRA_PACKAGES = {
    'cadquery': 'cadquery', 'build123d': 'build123d', 'OCP': 'cadquery-ocp',
    'manifold3d': 'manifold3d', 'pxr': 'usd-core',
}


def _package(name, version):
    # Distribution metadata is not evidence that the package can be imported.
    safe_version = version if version and re.fullmatch(r'[A-Za-z0-9.+!_-]+', version) else None
    return {'available': bool(version), 'version': safe_version,
            'version_check': 'metadata' if version else 'not_run',
            'hint': None if version else f'Install the {name} Python distribution if needed.'}


def _tool(name, found):
    return {'available': bool(found), 'version': None, 'version_check': 'not_run',
            'hint': None if found else f'Install or configure {name} if needed.'}


def inventory():
    rig = rig_doctor.doctor()
    packages = {name: _package(name, version) for name, version in rig['packages'].items()}
    for name, distribution in _EXTRA_PACKAGES.items():
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        packages[name] = _package(distribution, version)

    tools = {name: _tool(name, rig[name]) for name in ('ffmpeg', 'node', 'blender')}
    for name in ('ffprobe', 'openscad', 'freecadcmd', 'usdchecker'):
        tools[name] = _tool(name, shutil.which(name))
    tools['khronos_validator'] = _tool('Khronos glTF Validator', rig['khronos_validator'])

    if rig['blender']:
        try:
            probe = subprocess.run([rig['blender'], '--version'], capture_output=True,
                                   text=True, timeout=5, check=False)
            match = re.match(r'Blender\s+([0-9][A-Za-z0-9.+_-]*)', probe.stdout)
            tools['blender']['version_check'] = 'passed' if probe.returncode == 0 else 'failed'
            if probe.returncode == 0 and match:
                tools['blender']['version'] = match.group(1)
        except (OSError, subprocess.SubprocessError):
            tools['blender']['version_check'] = 'failed'
        if tools['blender']['version_check'] == 'failed':
            tools['blender']['hint'] = 'Check the Blender executable and its configuration.'

    return {'schema_version': 1,
            'core_available': all((packages['Pillow']['available'], tools['ffmpeg']['available'],
                                   tools['ffprobe']['available'])),
            'packages': packages, 'tools': tools, 'rendering_verified': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Output the inventory as JSON')
    args = parser.parse_args(argv)
    report = inventory()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print('Core 2D dependencies:', 'discovered' if report['core_available'] else 'missing')
        print('Discovery does not verify imports, tool operation, or rendering.')
        for group in ('packages', 'tools'):
            print(f'\n{group.capitalize()}:')
            for name, item in report[group].items():
                status = 'discovered' if item['available'] else 'missing'
                version = f", version {item['version']}" if item['version'] else ''
                print(f"  {name}: {status}{version} (version check: {item['version_check']})")
                if item['hint']:
                    print(f"    {item['hint']}")
    return 0 if report['core_available'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
