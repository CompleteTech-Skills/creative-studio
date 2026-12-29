"""Offline discovery and request validation for future interoperability work."""
import argparse
from decimal import Decimal, InvalidOperation
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate object key: {key}')
        result[key] = value
    return result


def _exact_float(token):
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise ValueError("JSON number outside the supported decimal range") from exc
    return 1 if value == 1 else value


def _is_executable(path):
    try:
        if not Path(path).is_file() or not os.access(path, os.X_OK):
            return False
    except OSError:
        return False
    if sys.platform == 'win32':
        # On Windows X_OK only checks existence. Never append an extension.
        extensions = os.environ.get('PATHEXT') or '.COM;.EXE;.BAT;.CMD'
        suffix = Path(path).suffix.upper()
        return bool(suffix) and suffix in extensions.upper().split(';')
    return True


def capabilities():
    """Discover local modules and executables without importing or running them."""
    modules = {}
    for name in ('pxr', 'pygltflib', 'io_scene_vrm'):
        try:
            available = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, AttributeError):
            available = False
        modules[name] = {'available': available}
    tools = {}
    for name in ('usdchecker', 'blender'):
        configured = os.environ.get('HATCH_BLENDER') if name == 'blender' else None
        if configured:
            path = configured if _is_executable(configured) else None
        else:
            path = shutil.which(name)
        tools[name] = {'available': path is not None, 'path': path}
    return {'schema_version': 1, 'modules': modules, 'tools': tools,
            'blender_usd_support': 'unverified', 'network_calls': False,
            'export_executed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('capabilities')
    validate = sub.add_parser('validate')
    validate.add_argument('--file', required=True)
    args = parser.parse_args(argv)
    if args.command == 'capabilities':
        print(json.dumps(capabilities(), sort_keys=True))
        return 0
    from interop_contracts import validate_usd_export_spec
    try:
        with open(args.file, encoding='utf-8') as stream:
            value = json.load(stream, object_pairs_hook=_unique_object, parse_float=_exact_float)
        validate_usd_export_spec(value)
    except (OSError, RecursionError, ValueError) as exc:
        print(json.dumps({'valid': False, 'error': str(exc)}))
        return 1
    print(json.dumps({'valid': True, 'export_executed': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
