"""Offline discovery of the native PBR material presets."""
import argparse
import json
import sys

from pbr_library_arch import presets as arch_presets
from pbr_library_contracts import PresetRegistry
from pbr_library_metals import metal_presets
from pbr_library_polymers import polymer_presets
from pbr_library_soft_optics import presets as soft_optics_presets
from rig_errors import RigError


def main(argv=None):
    parser = argparse.ArgumentParser(description='Discover offline PBR material presets.')
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', help='List all presets.')
    search = commands.add_parser('search', help='Search preset names and IDs.')
    search.add_argument('--query', required=True)
    show = commands.add_parser('show', help='Show a preset by exact ID.')
    show.add_argument('id')
    for command in (listing, search, show):
        command.add_argument('--json', action='store_true', help='Output full preset records as JSON.')
    args = parser.parse_args(argv)

    try:
        registry = PresetRegistry(metal_presets() + polymer_presets() + arch_presets() + soft_optics_presets())
        if args.command == 'show':
            result = registry.get(args.id)
        else:
            result = [registry.get(identifier) for identifier in registry.ids()]
            if args.command == 'search':
                query = args.query.casefold()
                result = [item for item in result if query in item['id'].casefold() or query in item['name'].casefold()]
        if args.json or args.command == 'show':
            print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False))
        elif result:
            for item in result:
                print(f"{item['id']}  |  {item['name']}  |  {item['category']}")
        else:
            print('No presets found.')
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), sort_keys=True), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
