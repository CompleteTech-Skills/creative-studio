"""Offline discovery and request validation for future interoperability work."""
import argparse
import importlib.util
import json
import shutil


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate object key: {key}')
        result[key] = value
    return result


def capabilities():
    """Discover local modules and executables without importing or running them."""
    modules = {}
    for name in ('pxr', 'pygltflib'):
        try:
            available = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, AttributeError):
            available = False
        modules[name] = {'available': available}
    tools = {}
    for name in ('usdchecker', 'blender'):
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
            value = json.load(stream, object_pairs_hook=_unique_object)
        validate_usd_export_spec(value)
    except (OSError, UnicodeError, ValueError) as exc:
        print(json.dumps({'valid': False, 'error': str(exc)}))
        return 1
    print(json.dumps({'valid': True, 'export_executed': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
