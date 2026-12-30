"""Read pinned legacy 2D documents and their inventoried resources.

This adapter keeps the native profile/cast/clip vocabulary intact.  The
AssetLibrary remains the authority for exact versions and bytes, and native
validators remain the authority for document meaning.
"""
from __future__ import annotations

import hashlib
from typing import Any

from asset_library import validate_legacy_document
from asset_library_types import AssetRef
from rig_errors import RigError


def _fail(message: str) -> None:
    raise RigError('LIBRARY_LEGACY', message)


def _records(value: Any, path: tuple[str, ...] = ()):
    """Yield native file-reference records without guessing at string fields."""
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            yield value, path
        for key, item in value.items():
            yield from _records(item, path + (str(key),))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _records(item, path + (str(index),))


def inspect_legacy_asset(library, reference: AssetRef, path: str, *, state: str | None = None,
                         drawing: str | None = None, cast_reference: AssetRef | None = None,
                         cast_path: str | None = None) -> dict:
    """Inspect a pinned native profile, cast or clip and return selected bytes.

    ``path`` names the native JSON document in the exact version inventory.
    Optional drawing selection resolves a native drawing's inventoried image.
    Supplying a cast for a clip adds the native cast-dependent validation; the
    default clip check intentionally remains structural.
    """
    manifest = library.inspect(reference)
    identity = manifest['identity']
    kind = identity['kind']
    if kind not in ('legacy-pet', 'legacy-cast', 'legacy-clip'):
        _fail('Unsupported legacy asset kind.')
    files = {item['path']: item for item in manifest['files']}
    record = files.get(path)
    if record is None:
        _fail('Native document path is not in this version inventory.')
    original = library.read_own_file(reference, path)
    if len(original) != record['bytes'] or hashlib.sha256(original).hexdigest() != record['sha256']:
        _fail('Native document bytes do not match the pinned inventory.')
    try:
        document = validate_legacy_document(kind, original)
    except (ValueError, TypeError) as exc:
        _fail(f'Native {kind} document failed validation: {type(exc).__name__}.')
    missing_dependencies = []
    for item, location in _records(document):
        declared = files.get(item['path'])
        if declared is None:
            missing_dependencies.append({'path': item['path'], 'sha256': item['sha256'],
                                         'reason': 'not-in-version-inventory',
                                         'field': '.'.join(location)})
        elif declared['sha256'] != item['sha256']:
            missing_dependencies.append({'path': item['path'], 'sha256': item['sha256'],
                                         'reason': 'inventory-hash-mismatch',
                                         'field': '.'.join(location)})

    if kind == 'legacy-clip' and cast_reference is not None:
        if cast_path is None:
            _fail('Cast-dependent clip validation requires an inventoried cast path.')
        cast_manifest = library.inspect(cast_reference)
        if cast_manifest['identity']['kind'] != 'legacy-cast':
            _fail('Clip validation dependency must be a legacy cast.')
        cast_file = next((item for item in cast_manifest['files'] if item['path'] == cast_path), None)
        if cast_file is None:
            _fail('Cast document path is not in its version inventory.')
        cast_bytes = library.read_own_file(cast_reference, cast_path)
        if hashlib.sha256(cast_bytes).hexdigest() != cast_file['sha256'] or len(cast_bytes) != cast_file['bytes']:
            _fail('Cast bytes do not match the pinned inventory.')
        try:
            cast_doc = validate_legacy_document('legacy-cast', cast_bytes)
        except (ValueError, TypeError) as exc:
            _fail(f'Pinned cast document failed validation: {type(exc).__name__}.')
        from production_contracts import validate_clip
        characters = {item['id'] + '@' + item['version']: item for item in cast_doc['characters']}
        validate_clip(document, characters)
    elif kind == 'legacy-clip':
        missing_dependencies.append({'kind': 'legacy-cast', 'reason': 'cast-dependent-validation-not-requested'})

    states = []
    drawings = []
    timing = None
    if kind == 'legacy-pet':
        states = [item['id'] for item in document['states']]
        timing = {item['id']: list(item['durations']) for item in document['states']}
        if state is not None and state not in states:
            _fail('Requested state is not present in the native profile.')
    elif kind == 'legacy-cast':
        for character in document['characters']:
            for component in character['components']:
                for name, item in component['drawings'].items():
                    drawings.append({'character': character['id'], 'component': component['id'],
                                     'drawing': name, 'reference': item.get('image')})
    else:
        timing = {'fps': document.get('fps'), 'duration_frames': document.get('duration_frames'),
                  'frames': document.get('frames')}

    selected_path = path
    if drawing is not None:
        candidates = [item for item, _ in _records(document) if item.get('id') == drawing or item.get('name') == drawing]
        # Drawing names may be keyed in the cast component map; match that native vocabulary.
        for character in document.get('characters', []):
            for component in character.get('components', []):
                if drawing in component.get('drawings', {}):
                    candidates.append(component['drawings'][drawing].get('image', {}))
        candidates = [item for item in candidates if isinstance(item, dict) and isinstance(item.get('path'), str)]
        if not candidates:
            _fail('Requested drawing has no native file reference.')
        selected_path = candidates[0]['path']
        if selected_path not in files:
            missing_dependencies.append({'path': selected_path, 'reason': 'not-in-version-inventory',
                                         'field': 'selection.drawing'})

    selected_record = files.get(selected_path)
    selected_bytes = None
    if selected_record is not None:
        selected_bytes = library.read_own_file(reference, selected_path)
        if hashlib.sha256(selected_bytes).hexdigest() != selected_record['sha256']:
            _fail('Selected bytes do not match the pinned inventory.')
    receipts = []
    for item, location in _records(document):
        key = '.'.join(location).lower()
        if 'receipt' in key or 'source' in key:
            receipts.append({'path': item['path'], 'sha256': item['sha256']})
    def collect_receipt_fields(value):
        if isinstance(value, dict):
            if isinstance(value.get('receipt_path'), str):
                receipt_path = value['receipt_path']
                receipt_hash = value.get('receipt_sha256')
                declared = files.get(receipt_path)
                available = declared is not None and (
                    receipt_hash is None or receipt_hash == declared['sha256'])
                receipts.append({'path': receipt_path, 'sha256': receipt_hash,
                                 'available': available})
                if not available:
                    missing_dependencies.append({'path': receipt_path, 'sha256': receipt_hash,
                        'reason': 'not-in-version-inventory' if declared is None else 'inventory-hash-mismatch',
                        'field': 'source-receipt'})
            for nested in value.values():
                collect_receipt_fields(nested)
        elif isinstance(value, list):
            for nested in value:
                collect_receipt_fields(nested)
    collect_receipt_fields(document)
    return {'reference': dict(reference), 'kind': kind, 'path': path,
            'sha256': record['sha256'], 'bytes': record['bytes'], 'document': document,
            'available_states': states, 'drawings': drawings, 'timing': timing,
            'style': document.get('style', document.get('style_refs')),
            'missing_dependencies': missing_dependencies,
            'source_receipts': receipts, 'selection_path': selected_path,
            'selection_sha256': selected_record['sha256'] if selected_record else None,
            'selection_bytes': selected_bytes}
