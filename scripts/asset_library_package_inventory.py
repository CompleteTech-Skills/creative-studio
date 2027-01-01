"""Deterministic, bounded inventories for exact AssetLibrary package closures.

This module reports retained content and evidence. It does not authorize
 distribution, format attribution, write archives, or restore assets.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from itertools import islice

from asset_library import MAX_LIBRARY_BYTES, MAX_VERSIONS
from asset_library_contracts import validate
from asset_library_types import AssetRef
from rig_errors import RigError

MAX_PACKAGE_BYTES = MAX_LIBRARY_BYTES


def _fail(message: str) -> None:
    raise RigError('LIBRARY_PACKAGE_INVENTORY', message)


def _ref_key(ref: AssetRef) -> tuple[str, str, str]:
    return ref['id'], ref['version'], ref['sha256']


def inventory(library, roots: Iterable[AssetRef], *, max_bytes: int = MAX_PACKAGE_BYTES) -> dict:
    """Inventory root versions and their declared dependency closures.

    Every logical file remains represented, even when its digest is shared.
    ``unique_bytes`` counts each digest once across payload and evidence bytes.
    The library's ``resolve`` and ``read_file`` methods verify exact manifests
    and provide authoritative payload reads.
    """
    if type(max_bytes) is not int or not 0 <= max_bytes <= MAX_PACKAGE_BYTES:
        _fail('Aggregate byte limit must be a bounded nonnegative integer.')
    try:
        root_list = list(islice(iter(roots), MAX_VERSIONS + 1))
    except TypeError:
        _fail('Root references must be an iterable of exact references.')
    if not root_list or len(root_list) > MAX_VERSIONS:
        _fail('Root references must be a nonempty bounded list.')
    for ref in root_list:
        validate(ref, 'AssetRef')

    versions: list[dict] = []
    files: list[dict] = []
    evidence: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    content: dict[str, int] = {}
    logical_bytes = 0
    pending = list(root_list)
    missing_evidence: list[dict] = []
    restricted: list[dict] = []
    while pending:
        ref = pending.pop(0)
        key = _ref_key(ref)
        if key in seen:
            continue
        if len(seen) >= MAX_VERSIONS:
            _fail('Dependency closure exceeds the version limit.')
        manifest = library.resolve(ref)
        validate(manifest, 'AssetVersion')
        resolved = (manifest['identity']['id'], manifest['version'], manifest['manifest_sha256'])
        if resolved != key:
            _fail('Resolved manifest does not match its pinned reference.')
        seen.add(key)
        exact_ref = dict(id=key[0], version=key[1], sha256=key[2])
        version_files = []
        logical_bytes += sum(record['bytes'] for record in manifest['files'])
        if logical_bytes > max_bytes:
            _fail('Aggregate package content exceeds the byte limit.')
        by_path = {record['path']: record for record in manifest['files']}
        for record in manifest['files']:
            data = library.read_file(exact_ref, record['path'])
            if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                _fail('Payload differs from its declared digest or byte count.')
            content[record['sha256']] = record['bytes']
            item = dict(reference=exact_ref, path=record['path'], sha256=record['sha256'],
                        bytes=record['bytes'], role=record['role'], required=record['required'])
            files.append(item)
            version_files.append(item)

        p = manifest['provenance']
        if not p.get('license_evidence'):
            missing_evidence.append(dict(reference=exact_ref, kind='license', path=None))
        # Source file records describe registered payloads. Source records
        # preserve acquisition identity and rights context for distribution.
        if not p.get('source_records'):
            missing_evidence.append(dict(reference=exact_ref, kind='source_record', path=None))
        kinds = [('license', p.get('license_evidence', [])),
                 ('permission', p.get('permissions', [])),
                 ('source', p.get('sources', []))]
        kinds.extend(('source_record', [entry['file']]) for entry in p.get('source_records', []))
        version_evidence = []
        for kind, records in kinds:
            for record in records:
                expected = by_path.get(record['path'])
                if expected is None or expected['sha256'] != record['sha256'] or expected['bytes'] != record['bytes']:
                    missing_evidence.append(dict(reference=exact_ref, kind=kind, path=record['path']))
                    continue
                data = library.read_file(exact_ref, record['path'])
                if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                    _fail('Evidence differs from its declared digest or byte count.')
                content[record['sha256']] = record['bytes']
                item = dict(reference=exact_ref, kind=kind, path=record['path'],
                            sha256=record['sha256'], bytes=record['bytes'])
                evidence.append(item)
                version_evidence.append(item)
        distribution = manifest['publication']['distribution']
        if distribution == 'restricted':
            restricted.append(exact_ref)
        versions.append(dict(reference=exact_ref, files=version_files,
                             evidence=version_evidence, distribution=distribution))
        pending.extend(dep['target'] for dep in manifest['dependencies'])
        pending.extend(manifest['provenance']['parents'])
        pending.extend(manifest['metadata']['style_refs'])

    unique_bytes = sum(content.values())
    return dict(roots=[dict(id=r['id'], version=r['version'], sha256=r['sha256']) for r in root_list],
                versions=versions, files=files, evidence=evidence,
                logical_file_count=len(files), unique_content_count=len(content),
                logical_bytes=logical_bytes, unique_bytes=unique_bytes,
                evidence_bytes=sum(item['bytes'] for item in evidence),
                distribution_evidence_complete=not missing_evidence,
                distribution_authorized=False, missing_evidence=missing_evidence, restricted_versions=restricted)
