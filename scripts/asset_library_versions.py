"""Exact asset version selection and immutable lifecycle records.

AssetLibrary owns files and persistence. Lifecycle events record local
selection. Existing owners retain authority for review, licensing and release.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
import tempfile
from pathlib import Path
from os import PathLike
from typing import Protocol

from asset_library import read_source_bytes, validate_legacy_document
from asset_library_contracts import ID_PATTERN, VERSION_PATTERN, seal, validate
from asset_library_types import AssetRef, AssetVersion
from rig_errors import RigError, decode_json, object_hash

MAX_EVENTS = 4096
MAX_CONSUMERS = 1024
MAX_BINDINGS = 1024
_EVENT_FIELDS = {'schema_version', 'operation', 'reference', 'previous', 'reason', 'consumers'}
_SELECTION_OPERATIONS = ('promote', 'rollback')


class LifecycleStore(Protocol):
    def resolve(self, reference: AssetRef) -> AssetVersion: ...
    def inspect(self, reference: AssetRef, *, verify_payloads: bool = True) -> AssetVersion: ...
    def read_file(self, reference: AssetRef, path: str) -> bytes: ...
    def register(self, manifest: AssetVersion, sources: dict[str, str | PathLike[str]], *,
                 expected_identity_refs: list[AssetRef] | None = None,
                 expected_source_refs: list[AssetRef] | None = None) -> AssetRef: ...
    def identity_references(self, identity: str) -> list[AssetRef]: ...
    def append_event(self, stream: str, *, expected_revision: int, document: dict) -> dict: ...
    def events(self, stream: str) -> list[dict]: ...


def fail(code, message):
    raise RigError('LIBRARY_VERSION_' + code, message)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(ID_PATTERN, value):
        fail('IDENTIFIER', 'Expected a canonical library identifier.')
    return value


def revision(value):
    if type(value) is not int or not 0 <= value < 2**53:
        fail('REVISION', 'Expected a bounded integer revision.')
    return value


def semver(value):
    if (not isinstance(value, str) or len(value) > 32
            or not re.fullmatch(VERSION_PATTERN, value)):
        fail('SEMVER', 'Expected an exact major.minor.patch version.')
    return tuple(map(int, value.split('.')))


def exact(reference):
    validate(reference, 'AssetRef')
    return deepcopy(reference)


def _payload(manifest):
    return {item['path']: (item['sha256'], item['bytes'], item['role'], item['required'])
            for item in manifest['files']}


def _interface_changes(older, newer):
    """Identify individual losses so an existing gap cannot hide another one."""
    breaking = set()
    additions = set()
    for key, before in older['compatibility'].items():
        after = newer['compatibility'][key]
        if before == after:
            continue
        if key in ('coordinate_system', 'unit_scale', 'rig_signature', 'skeleton_signature'):
            breaking.add((key, tuple(before) if isinstance(before, list) else before))
        else:
            breaking.update((key, value) for value in set(before) - set(after))
            additions.add(key)
    required = {f['path'] for f in newer['files'] if f['required']}
    breaking.update(('required-file-removal', f['path']) for f in older['files']
                    if f['required'] and f['path'] not in required)
    return breaking, additions


def _violations(older, newer):
    left, right = semver(older['version']), semver(newer['version'])
    if left[0] != right[0]:
        return set()
    losses, changes = _interface_changes(older, newer)
    if left[1] == right[1]:
        # Even additive capability changes need a minor release.
        losses.update((key, tuple(older['compatibility'][key])) for key in changes)
    return losses


def _source_credits(manifest):
    # File paths and roles can change without changing the credited bytes.
    return {(record['file']['sha256'], record['source_uri'], record['original_filename'],
             record['acquired_at'], record['author'], record.get('copyright_holder'))
            for record in manifest['provenance'].get('source_records', [])}


def _retain_rights(older, candidate, digests, credits):
    origin = older['provenance']
    current = candidate['provenance']
    version = older['version']
    if origin['fixture'] and not current['fixture']:
        fail('PROVENANCE', f'Retain fixture status from {version}.')
    if (older['publication']['distribution'] == 'restricted'
            and candidate['publication']['distribution'] != 'restricted'):
        fail('LICENSE', f'Retain restricted distribution from {version}.')
    if not set(candidate['metadata']['allowed_uses']) <= set(older['metadata']['allowed_uses']):
        fail('LICENSE', f'Cannot broaden allowed uses from {version}.')
    for field in ('license_evidence', 'permissions'):
        if not {f['sha256'] for f in origin[field]} <= {f['sha256'] for f in current[field]}:
            fail('LICENSE', f'Retain {field} from {version}.')
    if any(record[0] in digests and record not in credits for record in _source_credits(older)):
        fail('ATTRIBUTION', f'Retain source records for matching bytes from {version}.')


def compare_manifests(previous, candidate):
    """Compare exact inventories and declared compatibility for one identity."""
    validate(previous, 'AssetVersion')
    validate(candidate, 'AssetVersion')
    if previous['identity'] != candidate['identity']:
        fail('IDENTITY', 'New versions must preserve the complete stable identity.')
    left, right = _payload(previous), _payload(candidate)
    changed = sorted(path for path in left.keys() | right.keys() if left.get(path) != right.get(path))
    compatibility = {key: {'before': previous['compatibility'][key], 'after': candidate['compatibility'][key]}
                     for key in previous['compatibility']
                     if previous['compatibility'][key] != candidate['compatibility'][key]}
    losses, _ = _interface_changes(previous, candidate)
    breaking = {key for key, _ in losses}
    required = 'major' if breaking else 'minor' if compatibility else 'patch'
    before, after = semver(previous['version']), semver(candidate['version'])
    bumps = ('major', 'minor', 'patch')
    actual = next((bump for bump, old, new in zip(bumps, before, after) if old != new), None)
    if after < before:
        actual = None
    return dict(files=changed, compatibility=compatibility, breaking=sorted(breaking),
                minimum_bump=required, actual_bump=actual,
                allowed=actual is not None and bumps.index(actual) <= bumps.index(required))


def consumer_compatibility(manifest, consumers):
    """Match explicit required native signatures/capabilities for each consumer.

    Signatures come from native inspectors. Empty declarations cannot satisfy a
    required signature. This admission does not independently inspect geometry.
    """
    if not isinstance(consumers, list) or len(consumers) > MAX_CONSUMERS:
        fail('CONSUMER', 'Consumers must be a bounded list.')
    validate(manifest, 'AssetVersion')
    results = []
    names = set()
    for item in consumers:
        if not isinstance(item, dict) or set(item) != {'id', 'requirements'}:
            fail('CONSUMER', 'Consumer needs only id and explicit requirements.')
        name = identifier(item['id'])
        if name in names:
            fail('CONSUMER', 'Duplicate consumer identity.')
        names.add(name)
        requirements = item['requirements']
        if not isinstance(requirements, dict) or set(requirements) - set(manifest['compatibility']):
            fail('CONSUMER', 'Unknown compatibility requirement.')
        mismatches = []
        for key, required in requirements.items():
            actual = manifest['compatibility'][key]
            if isinstance(actual, list):
                if not isinstance(required, list) or any(not isinstance(v, str) for v in required) or len(required) > 128:
                    fail('CONSUMER', 'Required capabilities must be bounded string lists.')
                okay = set(required) <= set(actual)
            else:
                if type(required) is not type(actual) and not (type(required) in (int, float) and type(actual) in (int, float)):
                    fail('CONSUMER', 'Required scalar has the wrong type.')
                okay = required == actual
            if not okay:
                mismatches.append(key)
        results.append(dict(id=name, compatible=not mismatches, mismatches=mismatches))
    return results


def _event_stream(store, stream):
    events = store.events(stream)
    if not isinstance(events, list) or len(events) > MAX_EVENTS:
        fail('HISTORY', 'Metadata history exceeds its bound.')
    for index, item in enumerate(events, 1):
        if (not isinstance(item, dict) or set(item) != {'stream', 'revision', 'document'}
                or item['stream'] != stream or type(item['revision']) is not int
                or item['revision'] != index):
            fail('HISTORY', 'Malformed or noncontiguous metadata history.')
    return events


def _validate_consumer_evidence(consumers, operation):
    if (not isinstance(consumers, list) or len(consumers) > MAX_CONSUMERS
            or (operation == 'deprecate' and consumers)):
        fail('HISTORY', 'Invalid consumer evidence.')
    names = set()
    for item in consumers:
        if (not isinstance(item, dict) or set(item) != {'id', 'compatible', 'mismatches'}
                or item['compatible'] is not True or item['mismatches'] != []):
            fail('HISTORY', 'Invalid consumer evidence.')
        name = identifier(item['id'])
        if name in names:
            fail('HISTORY', 'Duplicate consumer evidence.')
        names.add(name)


def _rollback_target(state):
    return next((item['previous'] for item in reversed(state['history'])
                 if item['operation'] in _SELECTION_OPERATIONS and item['previous'] is not None
                 and item['previous'] != state['promoted'] and item['previous'] not in state['deprecated']), None)


class AssetVersions:
    def __init__(self, library: LifecycleStore):
        self.library = library

    def _stream(self, asset_id):
        return 'asset-version.' + hashlib.sha256(identifier(asset_id).encode('utf-8')).hexdigest()

    def state(self, asset_id):
        """Replay this asset's selection and retirement decisions."""
        asset_id = identifier(asset_id)
        events = _event_stream(self.library, self._stream(asset_id))
        result = dict(revision=0, promoted=None, deprecated=[], history=[])
        checked_references = set()
        for item in events:
            document = item['document']
            if (not isinstance(document, dict) or set(document) != _EVENT_FIELDS
                    or type(document['schema_version']) is not int or document['schema_version'] != 1):
                fail('HISTORY', 'Unknown lifecycle event fields/version.')
            reference = exact(document['reference'])
            operation = document['operation']
            if reference['id'] != asset_id or operation not in (*_SELECTION_OPERATIONS, 'deprecate'):
                fail('HISTORY', 'Lifecycle event has an invalid identity or operation.')
            if document['previous'] != result['promoted']:
                fail('HISTORY', 'Lifecycle event has a stale previous selection.')
            _reason(document['reason'])
            _validate_consumer_evidence(document['consumers'], operation)
            key = (reference['version'], reference['sha256'])
            if key not in checked_references:
                self.library.inspect(reference, verify_payloads=False)
                checked_references.add(key)
            if operation == 'rollback' and reference != _rollback_target(result):
                fail('HISTORY', 'Rollback must restore a retained previous selection.')
            if operation == 'deprecate':
                if reference == result['promoted'] or reference in result['deprecated']:
                    fail('HISTORY', 'Invalid deprecation of current/already deprecated version.')
                result['deprecated'].append(reference)
            else:
                if reference in result['deprecated']:
                    fail('HISTORY', 'Deprecated versions cannot be selected.')
                result['promoted'] = reference
            result['revision'] = item['revision']
            result['history'].append(deepcopy(document))
        return result

    def history(self, asset_id):
        """List registered exact references in numeric semantic-version order."""
        asset_id = identifier(asset_id)
        references = self.library.identity_references(asset_id)
        matching = (exact(ref) for ref in references if ref['id'] == asset_id)
        return sorted(matching, key=lambda ref: semver(ref['version']))

    def compare(self, previous, candidate):
        return compare_manifests(self.library.resolve(exact(previous)), self.library.resolve(exact(candidate)))

    def create(self, manifest, sources, *, previous=None, _expected_source_refs=None):
        """Register a new immutable version; originals and prior versions stay live."""
        validate(manifest, 'AssetVersion')
        known = self.history(manifest['identity']['id'])
        if previous is None and known:
            fail('PREVIOUS', 'Existing identities require an explicit previous version.')
        if previous is not None:
            before = self.library.resolve(exact(previous))
            comparison = compare_manifests(before, manifest)
            if not comparison['allowed']: fail('SEMVER', 'Version increment does not cover the changed native interface.')
            if exact(previous) not in manifest['provenance']['parents']:
                fail('PROVENANCE', 'A new version must retain its exact parent reference.')
            if before['metadata']['license'] != manifest['metadata']['license'] or before['metadata']['author'] != manifest['metadata']['author']:
                fail('ATTRIBUTION', 'Changing source attribution/license requires a separate audited rights migration.')
            version = semver(manifest['version'])
            digests = {f['sha256'] for f in manifest['files']}
            credits = _source_credits(manifest)
            for ref in known:
                other = semver(ref['version'])
                if other == version:
                    fail('SEMVER', 'Version already exists.')
                if other > version and other[0] != version[0]:
                    continue
                release = before if ref == previous else self.library.inspect(ref, verify_payloads=False)
                if other < version:
                    _retain_rights(release, manifest, digests, credits)
                    violations = _violations(release, manifest)
                else:
                    # Backports need not repair gaps already present between
                    # their parent and a directly registered higher release.
                    violations = _violations(manifest, release) - _violations(before, release)
                if violations:
                    fail('SEMVER', f"Version increment conflicts with {ref['version']}.")
        if not manifest['provenance']['fixture']:
            for parent in manifest['provenance']['parents']:
                if self.library.inspect(parent, verify_payloads=False)['provenance']['fixture']:
                    fail('PROVENANCE', 'A child must retain parent fixture status.')
        options = {'expected_identity_refs': known}
        if _expected_source_refs is not None:
            options['expected_source_refs'] = _expected_source_refs
        return self.library.register(deepcopy(manifest), sources, **options)

    def duplicate(self, reference, *, identity, version='1.0.0'):
        """Copy exact registered bytes to a new identity in this same library.

        Immutable dependency/parent/style references retain their complete
        verified closure in the canonical store. No native IDs inside payloads
        are rewritten, and no selection, preview or approval is inherited.
        """
        reference = exact(reference)
        source = self.library.resolve(reference)
        identity = deepcopy(identity)
        validate(identity, 'AssetIdentity')
        semver(version)
        if identity['id'] == reference['id']:
            fail('IDENTITY', 'Duplication requires an explicit different asset identity.')
        for field in ('kind', 'subtype', 'attribution'):
            if identity[field] != source['identity'][field]:
                fail('IDENTITY', 'Duplication must preserve source kind, subtype and attribution.')
        # History is sorted. Each occupied patch advances the first available backport.
        source_version = semver(reference['version'])
        major, minor, patch = source_version
        successor = (major, minor, patch + 1)
        digests = {item['sha256'] for item in source['files']}
        credits = _source_credits(source)
        source_history = self.history(reference['id'])
        for ref in source_history:
            release_version = semver(ref['version'])
            if release_version > successor:
                break
            if release_version == successor:
                successor = (major, minor, successor[2] + 1)
            release = source if ref == reference else self.library.inspect(ref, verify_payloads=False)
            if (release_version > source_version
                    and (release['metadata']['license'] != source['metadata']['license']
                         or release['metadata']['author'] != source['metadata']['author'])):
                fail('ATTRIBUTION', 'Retain source author and license from the patch history.')
            _retain_rights(release, source, digests, credits)
        candidate = deepcopy(source)
        candidate['identity'] = identity
        candidate['version'] = version
        candidate['metadata']['review_status'] = 'unreviewed'
        candidate['previews'] = []
        provenance = candidate['provenance']
        if reference not in provenance['parents']:
            provenance['parents'].append(reference)
        provenance['method'] = 'fixture' if provenance['fixture'] else 'derived'
        edit = 'Duplicated exact registered payload into a new library identity; native source IDs unchanged.'
        if edit not in provenance['edits']:
            provenance['edits'].append(edit)
        candidate['publication']['integration'] = 'not-exercised'
        candidate['publication']['visibility'] = 'private'
        candidate = seal(candidate)
        # register remains the only publication authority. It verifies the full
        # retained closure and performs expected-identity CAS inside its writer
        # transaction. Staging contains exact bytes and is never a second store.
        committed = None
        try:
            with tempfile.TemporaryDirectory(prefix='asset-duplicate-') as directory:
                staging = Path(directory).resolve(strict=True)
                sources = {}
                for index, record in enumerate(source['files']):
                    path = staging / str(index)
                    path.write_bytes(self.library._read_resolved_file(record))
                    sources[record['path']] = path
                committed = self.create(candidate, sources, _expected_source_refs=source_history)
        except OSError:
            if committed is not None:
                raise RigError('LIBRARY_VERSION_CLEANUP',
                               'Duplicate was published, but temporary staging cleanup failed.',
                               observed=committed) from None
            raise RigError('LIBRARY_VERSION_STAGING',
                           'Duplicate staging or publication failed; inspect the library before retrying.') from None
        return committed

    def promotion_plan(self, reference, *, consumers=None):
        """Inspect an exact candidate and report the revision used for selection."""
        reference = exact(reference)
        candidate = self.library.resolve(reference)
        state = self.state(reference['id'])
        if reference in state['deprecated']:
            fail('DEPRECATED', 'Deprecated versions cannot be promoted.')
        comparison = (compare_manifests(self.library.resolve(state['promoted']), candidate)
                      if state['promoted'] else None)
        checked = consumer_compatibility(candidate, [] if consumers is None else consumers)
        return dict(reference=reference, previous=state['promoted'], expected_revision=state['revision'],
                    comparison=comparison, consumers=checked,
                    compatible=all(x['compatible'] for x in checked),
                    affected_consumers=[x['id'] for x in checked],
                    invalidates=['binding', 'preview', 'render'] if state['promoted'] != reference else [],
                    grants_approval=False)

    def promote(self, reference, *, expected_revision, consumers=None, reason='Selected verified local version'):
        plan = self.promotion_plan(reference, consumers=consumers)
        if revision(expected_revision) != plan['expected_revision']:
            fail('CONFLICT', 'Reload stale lifecycle state before promotion.')
        if not plan['compatible']:
            fail('COMPATIBILITY', 'Candidate does not satisfy consumer requirements.')
        return self._append(plan, 'promote', reason)

    def rollback(self, asset_id, *, expected_revision, consumers=None, reason='Restore previous exact selection'):
        state = self.state(asset_id)
        if revision(expected_revision) != state['revision']:
            fail('CONFLICT', 'Reload stale lifecycle state before rollback.')
        prior = _rollback_target(state)
        if prior is None:
            fail('ROLLBACK', 'No retained previous selected version is available.')
        plan = self.promotion_plan(prior, consumers=consumers)
        if plan['expected_revision'] != expected_revision:
            fail('CONFLICT', 'Lifecycle changed while preparing rollback.')
        if not plan['compatible']:
            fail('COMPATIBILITY', 'Previous version no longer satisfies consumer requirements.')
        return self._append(plan, 'rollback', reason)

    def deprecate(self, reference, *, expected_revision, reason):
        reference = exact(reference)
        self.library.resolve(reference)
        state = self.state(reference['id'])
        if revision(expected_revision) != state['revision']:
            fail('CONFLICT', 'Reload stale lifecycle state before deprecation.')
        if state['promoted'] == reference or reference in state['deprecated']:
            fail('DEPRECATED', 'Select a replacement before deprecating the current version.')
        plan = dict(reference=reference, previous=state['promoted'],
                    expected_revision=expected_revision, consumers=[])
        return self._append(plan, 'deprecate', reason)

    def _append(self, plan, operation, reason):
        _reason(reason)
        if plan['expected_revision'] >= MAX_EVENTS:
            fail('LIMIT', 'Lifecycle history has reached its event budget.')
        document = dict(schema_version=1, operation=operation, reference=plan['reference'],
                        previous=plan['previous'], reason=reason, consumers=plan['consumers'])
        return self.library.append_event(
            self._stream(plan['reference']['id']),
            expected_revision=plan['expected_revision'], document=document,
        )


    def collections(self, reference):
        """Replay revision-checked collections for one verified exact version."""
        reference = exact(reference)
        self.library.resolve(reference)
        stream = 'asset-collections.' + reference['sha256']
        current = dict(revision=0, collections=[])
        for item in _event_stream(self.library, stream):
            document = item['document']
            if (not isinstance(document, dict)
                    or set(document) != {'schema_version', 'reference', 'collections'}
                    or type(document['schema_version']) is not int or document['schema_version'] != 1
                    or document['reference'] != reference):
                fail('HISTORY', 'Invalid collection history.')
            current = dict(revision=item['revision'], collections=_collections(document['collections']))
        return current

    def set_collections(self, reference, *, expected_revision, collections):
        reference = exact(reference)
        state = self.collections(reference)
        if revision(expected_revision) != state['revision']:
            fail('CONFLICT', 'Reload stale collection metadata.')
        if state['revision'] >= MAX_EVENTS:
            fail('LIMIT', 'Collection history has reached its event budget.')
        return self.library.append_event(
            'asset-collections.' + reference['sha256'], expected_revision=expected_revision,
            document=dict(schema_version=1, reference=reference, collections=_collections(collections)),
        )


def _collections(value):
    if (not isinstance(value, list) or len(value) > 128
            or any(not isinstance(item, str) for item in value) or len(set(value)) != len(value)):
        fail('COLLECTION', 'Collections must be a unique bounded list.')
    return sorted(identifier(item) for item in value)


def _reason(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 2048:
        fail('REASON', 'An explicit bounded reason is required.')


def _require_selectable(reference, state):
    if reference in state['deprecated']:
        fail('DEPRECATED', 'Deprecated versions cannot be selected for new bindings.')


class ScopedResolver:
    """Ordered explicit roots; persisted bindings contain names and exact refs."""
    def __init__(self, libraries, *, project_library=None):
        if not isinstance(libraries, list) or not 1 <= len(libraries) <= 32:
            fail('SCOPE', 'Configure one to 32 explicitly ordered library roots.')
        self.libraries = {}
        for entry in libraries:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                fail('SCOPE', 'Each library scope requires a name and store.')
            name, library = entry
            name = identifier(name)
            if name in self.libraries: fail('SCOPE', 'Duplicate library scope name.')
            self.libraries[name] = library
        if project_library is not None:
            identifier(project_library)
        if project_library is not None and project_library not in self.libraries:
            fail('SCOPE', 'Project library must be an explicitly configured root.')
        self.project_library = project_library

    def select(self, asset_id, *, reference=None):
        identifier(asset_id)
        if reference is not None and exact(reference)['id'] != asset_id:
            fail('IDENTITY', 'Exact reference has a different asset identity.')
        for name, library in self.libraries.items():
            versions = AssetVersions(library)
            if not versions.history(asset_id): continue
            state = versions.state(asset_id)
            chosen = exact(reference) if reference is not None else state['promoted']
            if chosen is None: fail('UNSELECTED', 'Highest precedence library has no explicit promoted version.')
            # A broken shadowing root fails closed, never falls through to a
            # same-named object in another library.
            _require_selectable(chosen, state)
            library.resolve(chosen)
            return dict(library=name, reference=chosen)
        fail('MISSING', 'Asset is absent from all explicitly configured roots.')

    def load(self, binding):
        if not isinstance(binding, dict) or set(binding) != {'library', 'reference'}:
            fail('BINDING', 'Binding requires an exact reference and library name.')
        library = self.libraries.get(identifier(binding['library']))
        if library is None: fail('SCOPE', 'Pinned library is unavailable; implicit fallback is forbidden.')
        return library.resolve(exact(binding['reference']))

    def bindings(self, project_id):
        if self.project_library is None: fail('SCOPE', 'Configure a project-local store for durable pins.')
        owner = self.libraries[self.project_library]
        stream = 'asset-bindings.' + hashlib.sha256(identifier(project_id).encode('utf-8')).hexdigest()
        state = dict(revision=0, bindings={})
        for item in _event_stream(owner, stream):
            doc = item['document']
            if not isinstance(doc, dict) or type(doc.get('schema_version')) is not int:
                fail('BINDING', 'Invalid project binding history.')
            if doc['schema_version'] == 1 and set(doc) == {'schema_version', 'bindings'}:
                # A v1 snapshot replaces all earlier slots.
                changes = doc['bindings']
                if not isinstance(changes, dict) or len(changes) > MAX_BINDINGS:
                    fail('BINDING', 'Invalid project binding collection.')
                state['bindings'] = {}
            elif doc['schema_version'] == 2 and set(doc) == {'schema_version', 'slot', 'binding'}:
                changes = {identifier(doc['slot']): doc['binding']}
            else:
                fail('BINDING', 'Invalid project binding history.')
            for name, binding in changes.items():
                if not isinstance(binding, dict) or set(binding) != {'library', 'reference'}:
                    fail('BINDING', 'Malformed exact binding.')
                state['bindings'][identifier(name)] = dict(
                    library=identifier(binding['library']), reference=exact(binding['reference']))
            if len(state['bindings']) > MAX_BINDINGS:
                fail('BINDING', 'Invalid project binding collection.')
            state['revision'] = item['revision']
        return state

    def bind(self, project_id, slot, binding, *, expected_revision):
        identifier(slot)
        binding = deepcopy(binding)
        self.load(binding)
        reference = binding['reference']
        versions = AssetVersions(self.libraries[binding['library']])
        lifecycle = versions.state(reference['id'])
        _require_selectable(reference, lifecycle)
        state = self.bindings(project_id)
        if revision(expected_revision) != state['revision']: fail('CONFLICT', 'Project binding snapshot is stale.')
        if state['revision'] >= MAX_EVENTS: fail('LIMIT', 'Binding history has reached its event budget.')
        if slot not in state['bindings'] and len(state['bindings']) >= MAX_BINDINGS:
            fail('LIMIT', 'Project binding count exceeds admission.')
        stream = 'asset-bindings.' + hashlib.sha256(project_id.encode('utf-8')).hexdigest()
        return self.libraries[self.project_library].append_event(
            stream, expected_revision=expected_revision,
            guard=(versions.library, versions._stream(reference['id']), lifecycle['revision']),
            document=dict(schema_version=2, slot=slot, binding=binding))


class LegacyMigration:
    """Non-destructive native adapters. Unsupported owners remain explicit.

    Migration retains exact originals in the new immutable library version. It
    never rewrites a source package, and rollback changes only a local selected
    version. Existing native validators continue to own native document meaning.
    """
    def __init__(self, library):
        self.library = library

    def preview(self, manifest, sources, *, native_path):
        validate(manifest, 'AssetVersion')
        kind = manifest['identity']['kind']
        if kind not in ('legacy-pet', 'legacy-cast', 'legacy-clip', 'rig'):
            fail('MIGRATION', 'No verified native migration adapter for this kind.')
        if native_path not in sources: fail('MIGRATION', 'Native source is absent from supplied inventory.')
        records = {item['path']: item for item in manifest['files']}
        if set(sources) != set(records): fail('MIGRATION', 'Migration requires the complete exact inventory.')
        source_hashes = {}
        for name, path in sources.items():
            content = read_source_bytes(path, records[name]['bytes'])
            digest = hashlib.sha256(content).hexdigest()
            if records[name]['sha256'] != digest or records[name]['bytes'] != len(content):
                fail('MIGRATION', 'Source differs from declared migration bytes.')
            source_hashes[name] = dict(sha256=digest, bytes=len(content))
            if name == native_path:
                document = validate_legacy_document(kind, content)
                fixture = False
                if kind == 'legacy-cast':
                    fixture = document['fixture']
                elif kind == 'rig':
                    source = document['source']
                    fixture = source['fixture'] or source['origin'] == 'procedural-fixture'
                elif kind == 'legacy-clip':
                    images = (frame['image']['provenance'] for frame in document['full_frames'])
                    fixture = any(image['fixture'] or image['kind'] == 'fixture' for image in images)
                if fixture and not manifest['provenance']['fixture']:
                    fail('MIGRATION', 'Native fixture status must be retained.')
                _native_reference_closure(document, records)
            elif records[name]['format'] in ('json', 'gltf') or name.lower().endswith('.json'):
                _native_reference_closure(decode_json(content), records)
            # JSON may be UTF-8, UTF-16 or UTF-32 with or without a BOM.
            # Allow zero padding around whitespace and the opening delimiter.
            # Decode the original verified bytes to check the actual encoding.
            elif re.match(rb'(?:\xef\xbb\xbf|\xff\xfe|\xfe\xff|\x00\x00\xfe\xff)?[ \t\r\n\x00]*[\[{]', content):
                try:
                    sidecar = decode_json(content)
                except RigError as exc:
                    # RTF, INI and binary files can share the prefix. Keep
                    # admission limits and duplicate-key errors fail-closed.
                    if isinstance(exc.__cause__, (json.JSONDecodeError, UnicodeDecodeError)):
                        continue
                    raise
                _native_reference_closure(sidecar, records)
        if records[native_path] not in manifest['provenance']['sources']:
            fail('MIGRATION', 'Original native source must remain provenance evidence.')
        plan = dict(schema_version=1, native_kind=kind, native_path=native_path,
                    manifest=deepcopy(manifest), sources=source_hashes,
                    source_mutation=False, native_id_preserved=True,
                    readiness='payload-verification-only')
        plan['sha256'] = object_hash(plan)
        return plan

    def apply(self, plan, sources):
        if not isinstance(plan, dict) or set(plan) != {'schema_version', 'native_kind', 'native_path', 'manifest', 'sources', 'source_mutation', 'native_id_preserved', 'readiness', 'sha256'}:
            fail('MIGRATION', 'Unknown migration plan fields.')
        saved = deepcopy(plan); expected = saved.pop('sha256')
        if object_hash(saved) != expected: fail('MIGRATION', 'Migration preview hash changed.')
        current = self.preview(plan['manifest'], sources, native_path=plan['native_path'])
        if current != plan: fail('MIGRATION', 'Migration source or plan changed after preview.')
        # register independently rereads and verifies all originals in its
        # transaction. Missing content cannot become ready through this adapter.
        reference = AssetVersions(self.library).create(plan['manifest'], sources)
        self.library.resolve(reference)
        return dict(reference=reference, native_kind=plan['native_kind'],
                    original_files=plan['sources'], source_mutation=False,
                    rollback='Select a retained previous version; immutable migrated bytes are never deleted.',
                    readiness='payload-verified', production_approved=False)


def _native_reference_closure(document, records):
    """Conservatively require every retained hash-bound native file reference.

    Native documents retain their original identifiers and path spellings. We do
    not rewrite a missing file into a plausible replacement or omit a reference
    because its role is not understood by the migration adapter.
    """
    pending = [document]; visited = 0
    while pending:
        item = pending.pop(); visited += 1
        if visited > 100000: fail('MIGRATION', 'Native reference graph exceeds migration budget.')
        if isinstance(item, dict):
            for path_key, hash_key in [('path', 'sha256'), ('receipt_path', 'receipt_sha256'),
                                       ('roundtrip_path', 'roundtrip_sha256')]:
                if (path_key == 'roundtrip_path'
                        and (path_key in item) != (hash_key in item)):
                    fail('MIGRATION', 'A native roundtrip reference must include both path and digest.')
                if path_key in item and hash_key in item:
                    path = item[path_key]
                    if not isinstance(path, str) or path not in records or records[path]['sha256'] != item[hash_key]:
                        fail('MIGRATION', 'A hash-bound native dependency is absent or mismatched.')
            pending.extend(item.values())
        elif isinstance(item, list): pending.extend(item)
