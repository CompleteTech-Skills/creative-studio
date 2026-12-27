"""Inspect and validate terrain hydrology requests without loading terrain engines."""
import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('capabilities')
    validation = commands.add_parser('validate')
    validation.add_argument('--file', required=True)
    args = parser.parse_args(argv)
    from terrain_hydrology_contracts import schemas, validate
    if args.command == 'capabilities':
        print(json.dumps({'schema_version': 1, 'kinds': list(schemas()),
                          'operations': ['capabilities', 'validate']}))
        return 0
    try:
        with open(args.file, encoding='utf-8') as source:
            request = json.load(source)
        validate(request)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        print(f'Invalid request: {exc}', file=sys.stderr)
        return 1
    print(json.dumps({'valid': True, 'kind': request['kind'], 'schema_version': 1}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
