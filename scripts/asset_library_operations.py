"""Named local operations over the existing owners of the asset library.

OPERATIONS is the only list of what is offered: the command line, its help,
`capabilities` and `hatch.py doctor` all read it. An operation checks its request,
then calls one owner. It never picks a latest version and never repeats a change
that another process made stale.
"""
from __future__ import annotations

from copy import deepcopy
import importlib
import os
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import asset_library_versions as lifecycle
from asset_library import MAX_VERSIONS, AssetLibrary
from asset_library_contracts import MAX_MANIFEST_BYTES, canonical_bytes, load_manifest, validate
from rig_errors import RigError

VERSION = '1.0.0'
# A registration request carries one complete manifest beside its source paths.
MAX_REQUEST_BYTES = 2 * MAX_MANIFEST_BYTES
MAX_PROBLEMS = 64


class OperationResult(TypedDict):
    schema_version: int
    operation: str
    applied: bool
    result: Any


class Operation(NamedTuple):
    method: str
    summary: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    changes: bool = False


_EDIT = ('reference', 'expected_revision')
_SELECT = ('consumers', 'reason')
OPERATIONS = {
    'list': Operation('_list', 'List registered exact references.', (), ('asset_id', 'limit')),
    'show': Operation('_show', 'Print the manifest of one exact version.', ('reference',)),
    'files': Operation('_files', 'List the files of one exact version.', ('reference',)),
    'verify': Operation('_verify', 'Check the content and dependencies of one exact version.', ('reference',)),
    'validate': Operation('_validate', 'Inspect the 3D content of one exact version.', ('reference',)),
    'register': Operation('_register', 'Register a sealed manifest and its files.',
                          ('manifest', 'sources'), ('expected_identity_refs',), True),
    'library.verify': Operation('_library_verify', 'Check the content of every registered version.'),
    'metadata.show': Operation('_metadata_show', 'Print tags, favorite, note and their revision.', ('reference',)),
    'metadata.update': Operation('_metadata_update', 'Change the note or the favorite mark.',
                                 _EDIT, ('note', 'favorite'), True),
    'tags.add': Operation('_tags_add', 'Add tags.', (*_EDIT, 'tags'), (), True),
    'tags.remove': Operation('_tags_remove', 'Remove tags.', (*_EDIT, 'tags'), (), True),
    'collections.show': Operation('_collections_show', 'Print collections and their revision.', ('reference',)),
    'collections.set': Operation('_collections_set', 'Replace the collections.',
                                 (*_EDIT, 'collections'), (), True),
    'version.list': Operation('_version_list', 'List the versions of one asset in numeric order.', ('asset_id',)),
    'version.state': Operation('_version_state', 'Print the selected version, its revision and history.',
                               ('asset_id',)),
    'version.compare': Operation('_version_compare', 'Compare two exact versions.', ('previous', 'candidate')),
    'version.promote': Operation('_version_promote', 'Select one exact version.', _EDIT, _SELECT, True),
    'version.rollback': Operation('_version_rollback', 'Select the previously selected version again.',
                                  ('asset_id', 'expected_revision'), _SELECT, True),
    'storage.stats': Operation('_storage_stats', 'Print verified counts and sizes.'),
    'storage.gc': Operation('_storage_gc', 'Remove content that no version uses.', (), ('plan_sha256',), True),
    'storage.upgrade': Operation('_storage_upgrade', 'Give an old library durable records.', (), (), True),
    'storage.recover': Operation('_storage_recover', 'Rebuild the index from the durable records.', (), (), True),
}


def fail(code, message, **details):
    raise RigError('LIBRARY_OPERATIONS_' + code, message, stage='asset-operations', **details)


def capabilities() -> dict:
    """Describe this interface without opening a library or an optional package."""
    changes = {'library.create', *(name for name, item in OPERATIONS.items() if item.changes)}
    return dict(schema_version=1, api_version=VERSION, command='python scripts/assets.py',
                delegation='python scripts/hatch.py assets',
                operations=sorted({'capabilities', *changes, *OPERATIONS}),
                needs_apply=sorted(changes), request_bytes=MAX_REQUEST_BYTES,
                exact_versions=True, local_only=True, production_approval=False)


def host_reason(exc) -> str:
    """Name a host failure without its text, which can hold a local path."""
    number = getattr(exc, 'errno', None)
    if type(number) is int:
        return os.strerror(number)
    return getattr(exc, 'sqlite_errorname', None) or type(exc).__name__


def public_report(exc: RigError) -> dict:
    """Return the report of a library failure without the local paths it may hold.

    The library names a source by its full path and repeats the text of the host
    error behind a failure. Names inside a version stay complete.
    """
    report, cause, seen = dict(exc.report), exc.__cause__ or exc.__context__, set()
    message = report['message']
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, OSError):
            for text in (str(cause), cause.filename, cause.filename2):
                if text and isinstance(text, str) and (text == str(cause) or os.path.isabs(text)):
                    message = message.replace(text, host_reason(cause))
        cause = cause.__cause__ or cause.__context__
    # A schema message repeats the refused value, which can be a whole request.
    report['message'] = message if len(message) <= 1024 else message[:1024] + '...'
    if report['asset'] and os.path.isabs(report['asset']):
        report['asset'] = os.path.basename(report['asset']) or None
    return report


def local_path(value) -> Path:
    """Follow linked folders that lead to a path, never a link at its end.

    The caller names these paths on purpose, and some hosts keep their temporary
    or home folder behind a link. The library's own readers refuse every link, so
    the folder is resolved here and the last name is left for them to check.
    """
    if not isinstance(value, (str, Path)) or not str(value) or '\0' in str(value):
        fail('PATH', 'Give an explicit local path.')
    try:
        path = Path(value).expanduser().absolute()
        if path.name in ('', '..'):
            return path.resolve(strict=True)
        return path.parent.resolve(strict=True) / path.name
    except (OSError, ValueError, RuntimeError) as exc:
        reason = host_reason(exc) if isinstance(exc, OSError) else 'the path is not valid here'
        raise RigError('LIBRARY_OPERATIONS_PATH', 'The folder of a given path cannot be used: ' + reason,
                       stage='asset-operations') from None


def create_library(path, *, apply=False, dry_run=False) -> OperationResult:
    """Create one new private library folder; its parent folder must exist."""
    _confirm(apply, dry_run)
    root = local_path(path)
    if os.path.lexists(root):
        fail('PATH', 'A library needs a new folder; this name already exists.')
    result = {} if dry_run else AssetLibrary(root, create=True).storage_status()
    return OperationResult(schema_version=1, operation='library.create', applied=not dry_run, result=result)


def _confirm(apply, dry_run):
    if type(apply) is not bool or type(dry_run) is not bool:
        fail('REQUEST', 'apply and dry_run must be booleans.')
    if apply and dry_run:
        fail('REQUEST', 'Choose either apply or dry_run.')
    if not (apply or dry_run):
        fail('APPLY', 'This operation changes the library. Ask for apply, or for dry_run to see the change first.')


def _admit(value, kind, message):
    """Report a request that breaks a library contract as a request failure."""
    try:
        return deepcopy(validate(value, kind))
    except RigError as exc:
        fail('REQUEST', message + ' ' + exc.report['message'])


def _call(check, value):
    """Run one of the owner's own request checks before anything is written."""
    try:
        return check(value)
    except RigError as exc:
        fail('REQUEST', exc.report['message'])


def _reference(value):
    return _admit(value, 'AssetRef', 'Expected an exact asset ID, version and manifest SHA-256.')


def _strings(value, name):
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        fail('REQUEST', 'Expected a list of one or more ' + name + '.')
    return list(dict.fromkeys(value))


class AssetOperations:
    """One library and its named operations; the caller owns the local files."""

    def __init__(self, library: str | Path | AssetLibrary):
        try:
            self.library = library if isinstance(library, AssetLibrary) else AssetLibrary(local_path(library))
        except OSError as exc:
            raise RigError('LIBRARY_OPERATIONS_IO', 'The library cannot be opened: ' + host_reason(exc) + '.',
                           stage='asset-operations') from None

    def execute(self, operation: str, parameters: dict | None = None, *,
                apply: bool = False, dry_run: bool = False) -> OperationResult:
        """Run one operation. A dry run makes every check that needs no write."""
        item = OPERATIONS.get(operation) if isinstance(operation, str) else None
        if item is None:
            fail('UNAVAILABLE', 'Unknown operation. Use capabilities to list the operations.')
        request = {} if parameters is None else parameters
        if not isinstance(request, dict) or any(not isinstance(name, str) for name in request):
            fail('REQUEST', 'Expected a JSON request object.')
        missing = [name for name in item.required if name not in request]
        unknown = sorted(set(request) - {*item.required, *item.optional})
        if missing:
            fail('REQUEST', operation + ' also needs: ' + ', '.join(missing) + '.', expected=list(item.required))
        if unknown:
            fail('REQUEST', operation + ' does not take every given field.',
                 expected=[*item.required, *item.optional], observed=[name[:64] for name in unknown[:16]])
        try:
            size = len(canonical_bytes(request))
        except RigError as exc:
            fail('REQUEST', 'The request is not valid JSON data: ' + exc.report['message'])
        if size > MAX_REQUEST_BYTES:
            fail('REQUEST', f'The request exceeds {MAX_REQUEST_BYTES} bytes.')
        if type(request.get('expected_revision', 0)) is not int or request.get('expected_revision', 0) < 0:
            fail('REQUEST', 'The expected revision must be a whole number from 0.')
        if 'asset_id' in request:
            _call(lifecycle.identifier, request['asset_id'])
        method = getattr(self, item.method)
        if item.changes:
            _confirm(apply, dry_run)
            result = method(deepcopy(request), apply)
        elif apply or dry_run:
            fail('REQUEST', operation + ' only reads; it takes neither apply nor dry_run.')
        else:
            result = method(deepcopy(request))
        return OperationResult(schema_version=1, operation=operation, applied=item.changes and apply, result=result)

    # Reading

    def _list(self, p):
        limit, asset_id = p.get('limit', MAX_VERSIONS), p.get('asset_id')
        if type(limit) is not int or not 1 <= limit <= MAX_VERSIONS:
            fail('REQUEST', f'The limit must be a whole number from 1 to {MAX_VERSIONS}.')
        references = [item for item in self.library.list_references() if asset_id in (None, item['id'])]
        return dict(total=len(references), references=references[:limit])

    def _show(self, p):
        return self.library.resolve(_reference(p['reference']))

    def _files(self, p):
        return self._show(p)['files']

    def _verify(self, p):
        self._show(p)
        return dict(reference=p['reference'], verified=True)

    def _validate(self, p):
        reference = _reference(p['reference'])
        try:
            owner = importlib.import_module('asset_library_validation')
        except ImportError as exc:
            fail('UNAVAILABLE', 'Inspecting 3D content needs an optional package that is not installed: '
                 + str(exc.name) + '.')
        return owner.validate_asset(self.library, reference)

    def _library_verify(self, p):
        # Each version is read once. Following every dependency from every
        # version, as resolve() does, would read shared content again and again.
        references = self.library.list_references()
        known = {(item['id'], item['version'], item['sha256']) for item in references}
        problems = []
        for reference in references:
            try:
                manifest = self.library.inspect(reference)
                targets = [item['target'] for item in manifest['dependencies']]
                targets += manifest['provenance']['parents'] + manifest['metadata']['style_refs']
                if any((item['id'], item['version'], item['sha256']) not in known for item in targets):
                    fail('MISSING', 'A version that this one depends on is absent.')
            except RigError as exc:
                report = public_report(exc)
                problems.append(dict(reference=reference, code=report['code'], message=report['message']))
        if problems:
            fail('DAMAGED', f'{len(problems)} of {len(references)} versions failed.',
                 observed=problems[:MAX_PROBLEMS],
                 correction='Run storage recover, or restore the content of the listed versions.')
        return dict(versions=len(references), verified=True)

    def _metadata_show(self, p):
        return self.library.annotations(_reference(p['reference']))

    def _collections_show(self, p):
        return lifecycle.AssetVersions(self.library).collections(_reference(p['reference']))

    def _version_list(self, p):
        return lifecycle.AssetVersions(self.library).history(p['asset_id'])

    def _version_state(self, p):
        return lifecycle.AssetVersions(self.library).state(p['asset_id'])

    def _version_compare(self, p):
        return lifecycle.AssetVersions(self.library).compare(_reference(p['previous']), _reference(p['candidate']))

    def _storage_stats(self, p):
        return self.library.storage_status()

    # Changing. Each owner checks the expected revision again under its writer
    # lock, so a change that another process made in between is refused there.

    def _register(self, p, commit):
        try:
            manifest = load_manifest(canonical_bytes(p['manifest']))
        except RigError as exc:
            fail('REQUEST', 'The manifest is not a sealed library version: ' + exc.report['message'])
        sources = p['sources']
        if not isinstance(sources, dict) or set(sources) != {item['path'] for item in manifest['files']}:
            fail('REQUEST', 'Sources must name one local file for each file of the manifest.')
        sources = {name: local_path(path) for name, path in sources.items()}
        history = None
        if 'expected_identity_refs' in p:
            if not isinstance(p['expected_identity_refs'], list):
                fail('REQUEST', 'expected_identity_refs must be a list. An empty list means a new asset.')
            history = [_reference(item) for item in p['expected_identity_refs']]
        if commit:
            return self.library.register(manifest, sources, expected_identity_refs=history)
        return dict(id=manifest['identity']['id'], version=manifest['version'], sha256=manifest['manifest_sha256'])

    def _annotate(self, p, commit, change):
        reference = _reference(p['reference'])
        current = self.library.annotations(reference)
        self._expect(p, current['revision'])
        proposed = {**current, 'revision': current['revision'] + 1, **change(current)}
        _admit(proposed, 'AssetAnnotations', 'The new tags or note are not valid.')
        if not commit:
            return proposed
        return self.library.update_annotations(reference, expected_revision=p['expected_revision'],
                                               **{name: proposed[name] for name in ('tags', 'favorite', 'note')})

    @staticmethod
    def _expect(p, current):
        if p['expected_revision'] != current:
            fail('CONFLICT', 'This was changed since you read it. Read it again, then repeat the change.',
                 expected=p['expected_revision'], observed=current)

    def _metadata_update(self, p, commit):
        fields = {name: p[name] for name in ('note', 'favorite') if name in p}
        if not fields:
            fail('REQUEST', 'Give a note, a favorite mark or both.')
        return self._annotate(p, commit, lambda current: fields)

    def _tags_add(self, p, commit):
        tags = _strings(p['tags'], 'tags')
        return self._annotate(p, commit, lambda current: dict(
            tags=current['tags'] + [tag for tag in tags if tag not in current['tags']]))

    def _tags_remove(self, p, commit):
        tags = _strings(p['tags'], 'tags')

        def change(current):
            absent = [tag for tag in tags if tag not in current['tags']]
            if absent:
                fail('REQUEST', 'This version does not have every tag to remove.', observed=absent[:16])
            return dict(tags=[tag for tag in current['tags'] if tag not in tags])
        return self._annotate(p, commit, change)

    def _collections_set(self, p, commit):
        owner, reference = lifecycle.AssetVersions(self.library), _reference(p['reference'])
        collections = _call(lifecycle._collections, p['collections'])
        if commit:
            owner.set_collections(reference, expected_revision=p['expected_revision'], collections=collections)
        else:
            self._expect(p, owner.collections(reference)['revision'])
        return dict(revision=p['expected_revision'] + 1, collections=collections)

    def _version_promote(self, p, commit):
        owner, reference = lifecycle.AssetVersions(self.library), _reference(p.pop('reference'))
        _call(lifecycle._reason, p.get('reason', 'default'))
        if commit:
            return owner.promote(reference, **p)
        plan = owner.promotion_plan(reference, consumers=p.get('consumers'))
        self._expect(p, plan['expected_revision'])
        return plan

    def _version_rollback(self, p, commit):
        owner, asset_id = lifecycle.AssetVersions(self.library), p.pop('asset_id')
        _call(lifecycle._reason, p.get('reason', 'default'))
        if commit:
            return owner.rollback(asset_id, **p)
        state = owner.state(asset_id)
        self._expect(p, state['revision'])
        target = lifecycle._rollback_target(state)
        if target is None:
            fail('CONFLICT', 'No retained previous selected version is available.')
        return owner.promotion_plan(target, consumers=p.get('consumers'))

    def _storage_gc(self, p, commit):
        plan = self.library.analyze_gc()
        if not commit:
            return plan
        # The digest covers every candidate. A plan can be far larger than a request.
        if p.get('plan_sha256') != plan['plan_sha256']:
            fail('CONFLICT', 'Give the plan_sha256 of a current dry run. The content may have changed since then.')
        return self.library.apply_gc(plan)

    def _storage_upgrade(self, p, commit):
        return self.library.upgrade_storage() if commit else self.library.storage_status()

    def _storage_recover(self, p, commit):
        return self.library.recover() if commit else self.library.storage_status()
