"""Read-only terminal discovery and exact-version inspection for local libraries."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import json
import sys

from asset_library import AssetLibrary, _fail
from asset_library_storage import Storage
from asset_library_versions import AssetVersions
from rig_errors import RigError


class _DiscoveryLibrary(AssetLibrary):
    """Use the library's validation paths without opening a writer."""
    def _initialize(self, create):
        self.database = self.root / 'library.sqlite3'
        self.storage = None
        with self._connect() as db:
            db.execute('BEGIN')
            flagged = self._durable_flag(db)
            self._reject_unpublished_stage(db, flagged)
            if db.execute('SELECT version FROM settings').fetchall() != [(1,)]:
                _fail('VERSION', 'Unsupported library storage schema.')
            self._refresh_mode(db)

    @contextmanager
    def _connect(self, initial=False):
        with super()._connect(initial, read_only=True) as db:
            yield db

    def _refresh_mode(self, db, *, writer=False):
        flagged = self._durable_flag(db)
        ready = os.path.lexists(self.root / 'records' / 'READY')
        if ready and not flagged:
            _fail('DURABILITY', 'Canonical storage is not sealed; run recovery or finish migration.')
        if flagged and not ready:
            _fail('DURABILITY', 'Required canonical records are missing.')
        if flagged and self.storage is None:
            self.storage = Storage(self)
            self.storage.validate_ready()

    def _begin_writer(self, db):
        # Whole-history comparisons can fail closed during publication; never
        # acquire a reserved lock or seal an interrupted migration here.
        self._begin_reader(db)

    def _events_locked(self, db, stream):
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='asset_events'").fetchone()
        if not exists:
            if self.storage and any(item['stream'] == stream for item in self.storage.event_records()):
                _fail('DURABILITY', 'Event index differs from durable history; run recover.')
            return []
        return super()._events_locked(db, stream)


def _reference(reference):
    return {'id': reference['id'], 'version': reference['version'],
            'manifest_sha256': reference['sha256']}


def _record(library, versions, reference, verify_payloads):
    manifest = library.inspect(reference, verify_payloads=verify_payloads)
    annotations = library.annotations(reference)
    state = versions.state(reference['id'])
    promoted = state['promoted'] == reference
    deprecated = reference in state['deprecated']
    return {
        'reference': _reference(reference),
        'current_selection': promoted,
        'deprecated': deprecated,
        'tags': annotations['tags'],
        'favorite': annotations['favorite'],
        'license': {
            'license': manifest['metadata'].get('license'),
            'allowed_uses': manifest['metadata'].get('allowed_uses', []),
            'distribution': manifest['publication'].get('distribution'),
            'license_evidence': manifest['provenance'].get('license_evidence', []),
        },
        'verification': {
            'metadata_read': 'successful',
            'payloads': 'verified' if verify_payloads else 'not_requested',
            'scope': 'exact version inventoried payload bytes' if verify_payloads else 'manifest and lifecycle metadata only',
            'technical_validation': 'not_performed',
        },
    }


def list_assets(root, limit=100, verify_payloads=False):
    """List a bounded set of references in an existing local library."""
    library = _DiscoveryLibrary(root)
    versions = AssetVersions(library)
    refs = library.list_references(limit=limit)
    return {'schema_version': 1, 'operation': 'list', 'limit': limit,
            'results': [_record(library, versions, ref, verify_payloads) for ref in refs],
            'verification': 'payloads explicitly verified' if verify_payloads else 'payload verification not requested; technical validation not performed'}


def inspect_asset(root, asset_id, version, verify_payloads=False):
    """Inspect one exact reference without selecting or changing it."""
    library = _DiscoveryLibrary(root)
    versions = AssetVersions(library)
    reference = next((item for item in library.list_references()
                      if item['id'] == asset_id and item['version'] == version), None)
    if reference is None:
        raise RigError('LIBRARY_MISSING', 'The exact asset version is absent.')
    value = _record(library, versions, reference, verify_payloads)
    manifest = library.inspect(reference, verify_payloads=verify_payloads)
    value['manifest'] = manifest
    return {'schema_version': 1, 'operation': 'inspect', 'result': value}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', help='List registered exact versions')
    listing.add_argument('root')
    listing.add_argument('--limit', type=int, default=100)
    listing.add_argument('--verify-payloads', action='store_true')
    listing.add_argument('--json', action='store_true', help='Emit stable JSON')
    detail = commands.add_parser('inspect', help='Inspect one exact version')
    detail.add_argument('root')
    detail.add_argument('id')
    detail.add_argument('version')
    detail.add_argument('--verify-payloads', action='store_true')
    detail.add_argument('--json', action='store_true', help='Emit stable JSON')
    args = parser.parse_args(argv)
    try:
        result = (list_assets(args.root, args.limit, args.verify_payloads) if args.command == 'list'
                  else inspect_asset(args.root, args.id, args.version, args.verify_payloads))
    except (RigError, OSError, ValueError) as error:
        # Host exceptions may include the caller's absolute root. Keep errors
        # useful without echoing machine-local paths into terminal output.
        report = (error.report if isinstance(error, RigError) else
                  {'code': 'ASSET_LIBRARY_CLI_ERROR',
                   'message': 'Cannot read the requested local library (' + type(error).__name__ + ').'})
        if args.json:
            print(json.dumps({'schema_version': 1, 'error': report}, indent=2, sort_keys=True))
        else:
            print(f"Error [{report.get('code', 'ERROR')}]: {report.get('message', error)}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    elif args.command == 'list':
        for item in result['results']:
            ref = item['reference']
            flags = ', '.join(name for name, enabled in (('current', item['current_selection']), ('deprecated', item['deprecated'])) if enabled) or 'unselected'
            print(f"{ref['id']} {ref['version']} {ref['manifest_sha256']} [{flags}] tags={','.join(item['tags']) or '(none)'} license={item['license']['license'] or '(unspecified)'}")
        print(result['verification'])
    else:
        item = result['result']
        print(f"{item['reference']['id']} {item['reference']['version']} {item['reference']['manifest_sha256']}")
        print(f"selection: {'current' if item['current_selection'] else 'not current'}; deprecated: {str(item['deprecated']).lower()}")
        print(f"tags: {', '.join(item['tags']) or '(none)'}")
        print(f"license: {item['license']['license'] or '(unspecified)'}; allowed uses: {', '.join(item['license']['allowed_uses']) or '(unspecified)'}")
        print(item['verification']['scope'] + '; technical validation not performed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
