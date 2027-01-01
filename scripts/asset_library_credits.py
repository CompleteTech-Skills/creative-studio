"""Build deterministic offline attribution and distribution credits."""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Iterable

from asset_library import AssetLibrary, MAX_VERSIONS
from rig_errors import RigError

MAX_ROOTS = 256
MAX_ENTRIES = 4096
MAX_TEXT = 4096


def _ref(value: str) -> dict:
    match = re.fullmatch(r'([a-z][a-z0-9_-]{0,63})@((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))#([0-9a-f]{64})', value)
    if not match:
        raise ValueError('reference must be ID@VERSION#SHA256')
    return dict(id=match[1], version=match[2], sha256=match[3])


def _safe(value):
    """Keep public declaration text bounded and never expose filesystem paths."""
    if isinstance(value, str):
        return value[:MAX_TEXT]
    return value


def _entry(manifest):
    metadata, provenance, publication = manifest['metadata'], manifest['provenance'], manifest['publication']
    evidence = {(item['path'], item['role'], item['sha256']) for item in provenance['license_evidence'] + provenance['permissions']}
    return {
        'identity': manifest['identity']['id'], 'version': manifest['version'],
        'digest': manifest['manifest_sha256'], 'name': _safe(manifest['identity']['name']),
        'attribution': _safe(manifest['identity']['attribution']),
        'author': _safe(metadata['author']), 'publisher': _safe(metadata['publisher']),
        'license': _safe(metadata['license']), 'declared_uses': sorted(metadata['allowed_uses']),
        'evidence': [dict(path=path, role=role, sha256=digest) for path, role, digest in sorted(evidence)],
        'source_records': [dict(path=record['file']['path'], role=record['file']['role'],
                                sha256=record['file']['sha256'], author=_safe(record['author']))
                           for record in sorted(provenance.get('source_records', []),
                                                key=lambda item: (item['file']['path'], item['file']['sha256']))],
        'distribution': publication['distribution'],
    }


def build_report(libraries: Iterable[AssetLibrary], roots: Iterable[dict]) -> dict:
    """Resolve root closure, inspect each exact version and report its declarations.

    A resolver failure is intentionally fatal: corrupt or missing payload is not
    equivalent to a missing attribution declaration.
    """
    libraries, roots = list(libraries), list(roots)
    if not libraries or len(libraries) > MAX_ROOTS or len(roots) > MAX_ROOTS:
        raise ValueError('library and root counts must be bounded and non-empty')
    if len(roots) > MAX_VERSIONS:
        raise ValueError('root count exceeds library bound')
    entries, root_map, missing, relationships = {}, {}, [], set()
    for root in roots:
        key = (root['id'], root['version'], root['sha256'])
        selected = None
        selected_library = None
        for library in libraries:
            try:
                selected = library.inspect(dict(id=key[0], version=key[1], sha256=key[2]),
                                           verify_payloads=True)
                selected_library = library
                break
            except RigError as exc:
                if exc.report.get('code') not in ('LIBRARY_MISSING', 'LIBRARY_NOT_FOUND'):
                    raise
        if selected is None:
            missing.append(dict(reference=dict(id=key[0], version=key[1], sha256=key[2]), reason='root_not_found'))
            continue
        try:
            selected_library.resolve(dict(id=key[0], version=key[1], sha256=key[2]))
        except RigError as exc:
            if exc.report.get('code') not in ('LIBRARY_MISSING', 'LIBRARY_NOT_FOUND'):
                raise
        root_id = '@'.join(key[:2]) + '#' + key[2]
        stack, visited = [dict(id=key[0], version=key[1], sha256=key[2])], set()
        while stack:
            reference = stack.pop()
            exact = (reference['id'], reference['version'], reference['sha256'])
            if exact in visited:
                continue
            visited.add(exact)
            if len(visited) > min(MAX_ENTRIES, MAX_VERSIONS):
                raise ValueError('dependency closure exceeds report bound')
            manifest = None
            for lib in libraries:
                try:
                    manifest = lib.inspect(reference, verify_payloads=True)
                    break
                except RigError as exc:
                    if exc.report.get('code') not in ('LIBRARY_MISSING', 'LIBRARY_NOT_FOUND'):
                        raise
            if manifest is None:
                missing.append(dict(reference=dict(id=exact[0], version=exact[1], sha256=exact[2]), reason='referenced_version_not_found'))
                continue
            identity = (manifest['identity']['id'], manifest['version'], manifest['manifest_sha256'])
            ident = '@'.join(identity[:2]) + '#' + identity[2]
            entry = entries.setdefault(ident, _entry(manifest))
            entry.setdefault('roots', []).append(root_id)
            root_map.setdefault(root_id, set()).add(ident)
            for dep in manifest['dependencies']:
                target = dep['target']
                relationships.add((ident, target['id'], target['version'], target['sha256'], 'dependency', dep['purpose']))
                stack.append(target)
            for kind, targets in (('parent', manifest['provenance']['parents']),
                                  ('style', manifest['metadata']['style_refs'])):
                for target in targets:
                    relationships.add((ident, target['id'], target['version'], target['sha256'], kind, ''))
                    stack.append(target)
    for entry in entries.values():
        entry['roots'] = sorted(set(entry['roots']))
        absent = [name for name in ('attribution', 'author', 'publisher', 'license') if not entry[name]]
        entry['missing_declarations'] = absent
        entry['missing_evidence'] = not bool(entry['evidence'])
        entry['missing_source_records'] = not bool(entry['source_records'])
    return {'schema_version': 1,
            'roots': [{'reference': key, 'entries': sorted(value)} for key, value in sorted(root_map.items())],
            'entries': [entries[key] for key in sorted(entries)],
            'relationships': [dict(source=source, target='@'.join((asset_id, version)) + '#' + digest,
                                   kind=kind, purpose=purpose)
                              for source, asset_id, version, digest, kind, purpose in sorted(relationships)],
            'missing_references': sorted(missing, key=lambda x: json.dumps(x, sort_keys=True))}


def collect_credits(library: AssetLibrary, roots: Iterable[dict]) -> dict:
    """Single-library convenience API used by tools and tests."""
    return build_report([library], roots)


def format_text(report: dict) -> str:
    lines = ['Credits']
    for entry in report['entries']:
        lines.extend([f"- {entry['name']} ({entry['identity']} {entry['version']})",
                      f"  Author: {entry['author'] or 'missing'}; Publisher: {entry['publisher'] or 'missing'}",
                      f"  Attribution: {entry['attribution'] or 'missing'}; License: {entry['license'] or 'missing'}",
                      f"  Uses: {', '.join(entry['declared_uses']) or 'none declared'}; Distribution: {entry['distribution']}"])
        if entry['evidence']:
            lines.append('  Evidence: ' + ', '.join(f"{item['path']} ({item['role']}, {item['sha256']})" for item in entry['evidence']))
        if entry['source_records']:
            lines.append('  Source records: ' + ', '.join(f"{item['path']} ({item['sha256']})" for item in entry['source_records']))
        if entry['missing_source_records']:
            lines.append('  Missing optional source evidence records')
        if entry['missing_evidence']:
            lines.append('  Missing license or permission evidence')
        if entry['missing_declarations']:
            lines.append('  Missing declarations: ' + ', '.join(entry['missing_declarations']))
    if report['missing_references']:
        lines.append('Missing referenced versions: ' + str(len(report['missing_references'])))
    return '\n'.join(lines)


format_credits = format_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', help='offline asset library directory')
    parser.add_argument('--reference', action='append', required=True, type=_ref)
    parser.add_argument('--format', choices=('json', 'text'), default='json')
    args = parser.parse_args(argv)
    try:
        report = build_report([AssetLibrary(args.library)], args.reference)
    except RigError as exc:
        print(f"credits report failed: {exc.report.get('code', 'LIBRARY_ERROR')}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f'credits report failed: {type(exc).__name__}', file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) if args.format == 'json' else format_text(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
