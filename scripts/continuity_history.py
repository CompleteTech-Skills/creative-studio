"""Read-only local inspection of continuity identity pins and revision history.

Field comparison reports document changes only. It does not inspect geometry,
render assets, or issue a review.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from continuity_contracts import canonical_bytes
from continuity_registry import IdentityRegistry


def _open_registry(path, asset_root):
    path, asset_root = Path(path), Path(asset_root)
    # IdentityRegistry is also the creation API. Inspection must never turn a
    # typo into a new database.
    if not path.is_file() or path.is_symlink():
        raise ValueError('CONTINUITY_PATH: existing registry database is required')
    if not asset_root.is_dir():
        raise ValueError('CONTINUITY_PATH: existing asset root is required')
    return IdentityRegistry(path, asset_root=asset_root)


def inspect_project(registry_path, asset_root, project_id):
    """Return verified current instance pins for a project."""
    with _open_registry(registry_path, asset_root) as registry:
        binding = registry.bindings(project_id)
        instances = []
        for instance in binding['document']['instances']:
            pin = instance['revision']
            revision = registry.revision(pin['revision_id'])
            if (revision['document']['identity_id'] != pin['identity_id']
                    or revision['document']['semantic_version'] != pin['semantic_version']
                    or revision['sha256'] != pin['sha256']):
                raise ValueError('CONTINUITY_REFERENCE: instance pin disagrees with verified revision')
            selected = registry.identity(pin['identity_id'])['selected_revision'] == pin['revision_id']
            instances.append(dict(instance_id=instance['instance_id'], entity_id=instance['entity_id'],
                identity_id=pin['identity_id'], revision_id=pin['revision_id'],
                semantic_version=pin['semantic_version'], sha256=pin['sha256'],
                selected=selected, deprecated=revision['deprecated']))
        return dict(project_id=project_id, bindings_sha256=binding['sha256'], instances=instances,
                    geometry_inspected=False, visual_approval=False)


def inspect_identity(registry_path, asset_root, identity_id):
    """Return verified selection and immutable revision pins for an identity."""
    with _open_registry(registry_path, asset_root) as registry:
        current = registry.identity(identity_id)
        rows = registry.db.execute(
            'SELECT id FROM revisions WHERE identity_id=? ORDER BY version,id', (identity_id,)).fetchall()
        revisions = []
        for (revision_id,) in rows:
            revision = registry.revision(revision_id)
            revisions.append(dict(revision_id=revision_id, semantic_version=revision['document']['semantic_version'],
                                  sha256=revision['sha256'], selected=revision_id == current['selected_revision'],
                                  deprecated=revision['deprecated']))
        return dict(identity_id=identity_id, selected_revision=current['selected_revision'],
                    selected_pin=current['selected_pin'], revisions=revisions,
                    geometry_inspected=False, visual_approval=False)


def history_page(registry_path, asset_root, *, limit=100, cursor=None):
    """Read one stable, bounded registry history page."""
    with _open_registry(registry_path, asset_root) as registry:
        return registry.history_page(limit=limit, cursor=cursor)


def compare_revisions(registry_path, asset_root, before_id, after_id):
    """Compare verified revision fields and mark geometry as uninspected."""
    with _open_registry(registry_path, asset_root) as registry:
        result = registry.compare(before_id, after_id)
        result['change_kind'] = 'field_changes'
        result['geometric_inspection'] = 'not_performed'
        return result


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True, help='existing continuity SQLite registry')
    parser.add_argument('--asset-root', type=Path, required=True, help='existing root for pinned references')
    commands = parser.add_subparsers(dest='command', required=True)
    project = commands.add_parser('project', help='show verified current instance pins')
    project.add_argument('project_id')
    identity = commands.add_parser('identity', help='show verified identity selection and revisions')
    identity.add_argument('identity_id')
    history = commands.add_parser('history', help='read one bounded history page')
    history.add_argument('--limit', type=int, default=100)
    history.add_argument('--cursor', help='opaque cursor returned by a previous page')
    compare = commands.add_parser('compare', help='compare fields in two verified revisions')
    compare.add_argument('before_revision_id')
    compare.add_argument('after_revision_id')
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == 'project':
            result = inspect_project(args.registry, args.asset_root, args.project_id)
        elif args.command == 'identity':
            result = inspect_identity(args.registry, args.asset_root, args.identity_id)
        elif args.command == 'history':
            result = history_page(args.registry, args.asset_root, limit=args.limit, cursor=args.cursor)
        else:
            result = compare_revisions(args.registry, args.asset_root,
                                       args.before_revision_id, args.after_revision_id)
        sys.stdout.buffer.write(canonical_bytes(result) + b'\n')
        return 0
    except (ValueError, OSError) as exc:
        message = str(exc)
        code, _, detail = message.partition(':')
        if isinstance(exc, OSError):
            code, detail = 'CONTINUITY_PATH', 'registry or asset root cannot be accessed'
        sys.stdout.buffer.write(canonical_bytes(dict(
            error=detail.strip() or 'Continuity request failed', code=code)) + b'\n')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
