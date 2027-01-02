"""Read-only reports of exact asset versions used by supplied projects."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from asset_library import AssetLibrary
from asset_library_versions import AssetVersions, ScopedResolver, fail
from rig_errors import RigError

MAX_PROJECTS = 256


def _key(reference):
    return (reference['id'], reference['version'], reference['sha256'])


def inspect_usage(resolver: ScopedResolver, project_ids: list[str]) -> dict:
    """Report direct slot bindings in an explicit, bounded set of projects."""
    if not isinstance(project_ids, list) or not 1 <= len(project_ids) <= MAX_PROJECTS:
        fail('PROJECTS', f'Project IDs must contain 1 to {MAX_PROJECTS} entries.')
    if any(not isinstance(item, str) for item in project_ids):
        fail('PROJECTS', 'Project IDs must be strings.')
    if len(set(project_ids)) != len(project_ids):
        fail('PROJECTS', 'Project IDs must be unique.')
    projects, grouped, unresolved = [], {}, []
    identities = set()
    for project_id in project_ids:
        state = resolver.bindings(project_id)
        slots = {}
        for slot, binding in sorted(state['bindings'].items()):
            reference = binding['reference']
            identities.add(reference['id'])
            row = {'library': binding['library'], 'reference': reference}
            try:
                library = resolver.libraries[binding['library']]
                manifest = resolver.load(binding)
                lifecycle = AssetVersions(library).state(reference['id'])
                deprecated = reference in lifecycle['deprecated']
                row.update(selected_version=manifest['version'], deprecated=deprecated)
                key = _key(reference)
                grouped.setdefault(key, {'reference': reference, 'uses': []})['uses'].append(
                    {'project': project_id, 'slot': slot, 'revision': state['revision'],
                     'selected_version': manifest['version'], 'deprecated': deprecated})
            except (RigError, KeyError) as exc:
                code = exc.report.get('code', 'LIBRARY_VERSION_SCOPE') if isinstance(exc, RigError) else 'LIBRARY_VERSION_SCOPE'
                row.update(status='unresolved', error_code=code)
                unresolved.append({'project': project_id, 'slot': slot,
                                   'revision': state['revision'], 'library': binding['library'],
                                   'reference': reference, 'error_code': code})
            slots[slot] = row
        projects.append({'id': project_id, 'revision': state['revision'], 'slots': slots})

    # Compare direct uses against the exact references in every configured root.
    catalog = {}
    for library in resolver.libraries.values():
        for ref in library.list_references():
            catalog[_key(ref)] = ref
    # A reference with a broken or unavailable payload is still directly used
    # by its project binding; it belongs under unresolved, never unused.
    used = set(grouped) | {_key(item['reference']) for item in unresolved}
    unused = [catalog[key] for key in sorted(catalog) if key not in used]
    identity_rows = {}
    for identity in sorted(identities):
        versions = sorted({ref['version'] for key, ref in catalog.items() if ref['id'] == identity})
        selected = {key[1] for key in used if key[0] == identity}
        identity_rows[identity] = {'versions': versions, 'differing_versions': len(selected) > 1}
    return {'schema_version': 1, 'coverage': 'supplied-projects-only',
            'projects_supplied': list(project_ids), 'projects': projects,
            'groups': [grouped[key] for key in sorted(grouped)],
            'identities': identity_rows, 'unresolved': unresolved, 'unused': unused}


def _library_spec(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('library must be NAME=PATH')
    name, path = value.split('=', 1)
    if not name or not path:
        raise argparse.ArgumentTypeError('library must be NAME=PATH')
    return name, path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', action='append', type=_library_spec, required=True,
                        metavar='NAME=PATH', help='explicit library root; repeat in precedence order')
    parser.add_argument('--project-library', required=True, help='name of project binding library')
    parser.add_argument('--project-id', action='append', required=True, help='project ID; repeat up to 256 times')
    args = parser.parse_args(argv)
    try:
        roots = [(name, AssetLibrary(Path(path))) for name, path in args.library]
        result = inspect_usage(ScopedResolver(roots, project_library=args.project_library), args.project_id)
    except (RigError, ValueError) as exc:
        code = exc.report.get('code', 'USAGE') if isinstance(exc, RigError) else 'USAGE'
        print(json.dumps({'error': code, 'message': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
