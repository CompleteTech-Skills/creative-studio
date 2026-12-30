"""Package a validated Director bundle and its exact portable file closure."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from director_contracts import MAX_FILES, MAX_TOTAL_BYTES, _read_artifact, artifact_references, validate_bundle
from reproducible_archive import pack as pack_archive
from rig_errors import decode_json

INVENTORY_NAME = 'director-source-inventory.json'


def _stage():
    """Create a private staging directory; kept separate for failure injection."""
    return tempfile.TemporaryDirectory(prefix='director-source-')


def _reference_key(ref):
    return ref['artifact_id'], ref['semantic_version']


def _collect(documents, root):
    """Resolve and verify all reachable refs, expanding inventories recursively."""
    found = {}
    pending = [ref for document in documents for ref in artifact_references(document)]
    total = 0
    while pending:
        ref = pending.pop()
        key = _reference_key(ref)
        previous = found.get(key)
        if previous is not None:
            if previous != ref:
                raise ValueError('conflicting artifact reference')
            continue
        path = ref['path']
        if any(item['path'] == path and item != ref for item in found.values()):
            raise ValueError('conflicting artifact path')
        if len(found) >= MAX_FILES:
            raise ValueError('artifact closure exceeds file limit')
        payload = _read_artifact(root, ref)
        total += len(payload)
        if total > MAX_TOTAL_BYTES:
            raise ValueError('artifact closure exceeds byte limit')
        found[key] = ref
        pending.extend(ref['dependencies'])
        if ref['kind'] == 'director-inventory':
            inventory = decode_json(payload)
            if not isinstance(inventory, list):
                raise ValueError('inventory must contain a list')
            pending.extend(inventory)
    return found


def _document_bytes(documents, refs, root):
    """Require referenced Director document bytes and preserve them verbatim."""
    expected = {}
    for document in documents:
        if 'id' in document:
            expected[document['id']] = document
    result = {}
    for ref in refs.values():
        if ref['kind'].startswith('director-') and ref['kind'] != 'director-inventory':
            document = expected.get(ref['artifact_id'])
            if document is None:
                continue
            payload = _read_artifact(root, ref)
            if decode_json(payload) != document:
                raise ValueError('Director document bytes differ from supplied bundle')
            result[ref['path']] = payload
    return result


def _verify_archive(path, expected, manifest):
    with zipfile.ZipFile(path, 'r') as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or INVENTORY_NAME not in names:
            raise ValueError('packed archive has invalid members')
        if set(names) != set(expected) | {INVENTORY_NAME}:
            raise ValueError('packed archive members differ from verified closure')
        if json.loads(archive.read(INVENTORY_NAME)) != manifest:
            raise ValueError('packed inventory differs from verified inventory')
        for name, data in expected.items():
            packed = archive.read(name)
            if packed != data:
                raise ValueError('packed bytes differ from verified source')
            if name != INVENTORY_NAME:
                record = next((item for item in manifest['files'] if item['path'] == name), None)
                if record is None or record['size'] != len(packed) or record['sha256'] != hashlib.sha256(packed).hexdigest():
                    raise ValueError('packed member does not match inventory')


def pack(documents, root, destination):
    """Write a deterministic ZIP containing validated documents and exact refs.

    The destination must be new. Publication uses a same-directory hard link so
    an occupied path cannot be replaced, including in a concurrent race.
    """
    validate_bundle(documents, root=root)
    refs = _collect(documents, root)
    document_bytes = _document_bytes(documents, refs, root)
    files = {}
    for ref in refs.values():
        files[ref['path']] = _read_artifact(root, ref)
    files.update(document_bytes)
    if INVENTORY_NAME in files:
        raise ValueError('reserved inventory path is referenced by the project')
    manifest = {'files': [
        {'path': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        for name, data in sorted(files.items())
    ]}
    destination = Path(destination)
    parent = destination.parent
    if not parent.is_dir():
        raise FileNotFoundError('destination parent does not exist')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('destination already exists')
    with _stage() as stage_name:
        stage = Path(stage_name)
        for name, data in files.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        inventory_data = (json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '\n').encode('utf-8')
        (stage / INVENTORY_NAME).write_bytes(inventory_data)
        # Re-read the private tree before handing it to the generic archive writer.
        expected = {}
        for name, original in files.items():
            actual = (stage / name).read_bytes()
            if actual != original:
                raise ValueError('staged source bytes changed')
            expected[name] = actual
        expected[INVENTORY_NAME] = inventory_data
        descriptor, temporary_name = tempfile.mkstemp(prefix='.director-source-', suffix='.zip', dir=parent)
        os.close(descriptor)
        temp_archive = Path(temporary_name)
        try:
            pack_archive(stage, [*files, INVENTORY_NAME], temp_archive, 'zip')
            _verify_archive(temp_archive, expected, manifest)
            # The archive temporary is in the destination parent, so a hard
            # link gives an atomic, same-filesystem, no-replace publication.
            # If the filesystem cannot provide that operation, fail closed.
            os.link(temp_archive, destination)
        finally:
            try:
                temp_archive.unlink()
            except FileNotFoundError:
                pass
    return manifest
