"""Immutable validated Editor3D binding checkpoints; native files stay external."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import re
from editor3d_contracts import MAX_DOCUMENT_BYTES, contract_hash, validate_contract, validate_project_bundle
from rig_errors import RigError, decode_json, require

MAX_BUNDLE_BYTES = 32 * 1024 * 1024


def _bytes(value):
    validate_contract(value)
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def save_checkpoint(root, revision, project, scenes, nodes, assets, animations, *, expected_revision, expected_project_sha256):
    """Save an immutable revision directory and return its path and digest receipt."""
    require(type(expected_revision) is int and expected_revision >= 0,
            'EDITOR3D_CHECKPOINT_STALE', 'Expected revision must be a nonnegative integer.', stage='editor3d-checkpoint')
    require(isinstance(expected_project_sha256, str) and re.fullmatch(r'[0-9a-f]{64}', expected_project_sha256) is not None,
            'EDITOR3D_CHECKPOINT_STALE', 'Expected project digest must be a SHA-256 value.', stage='editor3d-checkpoint')
    validate_project_bundle(project, scenes, nodes, assets, animations)
    validate_contract(revision)
    require(revision['kind'] == 'editor3d-revision' and revision['project_id'] == project['id'], 'EDITOR3D_CHECKPOINT_REVISION', 'Revision must belong to the supplied project.', stage='editor3d-checkpoint')
    candidate_digest = contract_hash(project)
    initial = expected_revision == 0 and revision['number'] == 0
    require((initial and project['revision'] == 0 and revision['parent'] is None
             and candidate_digest == expected_project_sha256) or
            (not initial and project['revision'] == expected_revision + 1
             and revision['number'] == expected_revision + 1
             and revision['parent'] is not None),
            'EDITOR3D_CHECKPOINT_STALE', 'Project revision or expected parent digest changed.', stage='editor3d-checkpoint')
    require(revision['project_sha256'] == candidate_digest, 'EDITOR3D_CHECKPOINT_DIGEST', 'Revision project digest differs.', stage='editor3d-checkpoint')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if initial:
        require(revision['parent'] is None and candidate_digest == expected_project_sha256,
                'EDITOR3D_CHECKPOINT_PARENT', 'Initial revision must have no parent and match its expected digest.', stage='editor3d-checkpoint')
    else:
        parent_path = root / f'{expected_revision:010d}'
        require(parent_path.is_dir(), 'EDITOR3D_CHECKPOINT_STALE', 'Expected parent checkpoint is missing.', stage='editor3d-checkpoint')
        parent = load_checkpoint(parent_path)
        require(parent['revision']['number'] == expected_revision, 'EDITOR3D_CHECKPOINT_STALE', 'Expected parent revision differs.', stage='editor3d-checkpoint')
        parent_digest = contract_hash(parent['project'])
        require(parent['revision']['project_id'] == project['id'] and parent_digest == expected_project_sha256,
                'EDITOR3D_CHECKPOINT_STALE', 'Published parent project digest changed.', stage='editor3d-checkpoint')
        require(revision['parent']['id'] == parent['revision']['id']
                and revision['parent']['sha256'] == contract_hash(parent['revision']),
                'EDITOR3D_CHECKPOINT_PARENT', 'Revision parent pointer does not bind the published parent revision.', stage='editor3d-checkpoint')
    target = root / f"{revision['number']:010d}"
    payloads = {'project.json': _bytes(project), 'revision.json': _bytes(revision)}
    for group, values in (('scenes', scenes), ('nodes', nodes), ('assets', assets), ('animations', animations)):
        for value in values:
            payloads[f'{group}/{value["id"]}.json'] = _bytes(value)
    require(sum(map(len, payloads.values())) <= MAX_BUNDLE_BYTES, 'EDITOR3D_CHECKPOINT_SIZE', 'Checkpoint exceeds its byte limit.', stage='editor3d-checkpoint')
    manifest = {'schema_version': 1, 'files': {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'document_sha256': contract_hash(decode_json(data))} for name, data in sorted(payloads.items())}}
    payloads['manifest.json'] = (json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n').encode()
    stage = Path(tempfile.mkdtemp(prefix='.editor3d-checkpoint-', dir=root))
    try:
        for name, data in payloads.items():
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open('xb') as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
        for name, entry in manifest['files'].items():
            data = (stage / name).read_bytes()
            require(len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256'], 'EDITOR3D_CHECKPOINT_VERIFY', 'Staged checkpoint verification failed.', stage='editor3d-checkpoint')
        loaded = load_checkpoint(stage)
        require(loaded['revision'] == revision and loaded['project'] == project, 'EDITOR3D_CHECKPOINT_VERIFY', 'Staged documents failed contract revalidation.', stage='editor3d-checkpoint')
        from atomic_publish import _rename_no_replace
        _rename_no_replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {'path': target, 'revision': revision['number'], 'project_sha256': contract_hash(project), 'manifest_sha256': hashlib.sha256((target / 'manifest.json').read_bytes()).hexdigest()}


def load_checkpoint(path, *, max_bytes=MAX_BUNDLE_BYTES):
    """Reload a published bundle with per-document and total byte limits."""
    require(type(max_bytes) is int and max_bytes > 0,
            'EDITOR3D_CHECKPOINT_SIZE', 'Checkpoint byte limit must be positive.', stage='editor3d-checkpoint')
    path = Path(path)
    try:
        manifest_path = path / 'manifest.json'
        manifest_info = manifest_path.lstat()
        require(stat.S_ISREG(manifest_info.st_mode) and manifest_info.st_size <= MAX_DOCUMENT_BYTES,
                'EDITOR3D_CHECKPOINT_SIZE', 'Manifest is not a bounded regular file.', stage='editor3d-checkpoint')
        with manifest_path.open('rb') as stream:
            manifest_data = stream.read(MAX_DOCUMENT_BYTES + 1)
        manifest = decode_json(manifest_data, max_bytes=MAX_DOCUMENT_BYTES)
        require(isinstance(manifest, dict) and set(manifest) == {'schema_version', 'files'} and manifest['schema_version'] == 1 and isinstance(manifest['files'], dict), 'EDITOR3D_CHECKPOINT_MANIFEST', 'Invalid manifest.', stage='editor3d-checkpoint')
        require(all(isinstance(n, str) and isinstance(e, dict) and set(e) == {'bytes', 'sha256', 'document_sha256'}
                    and type(e['bytes']) is int and 0 <= e['bytes'] <= MAX_DOCUMENT_BYTES
                    and all(isinstance(e[k], str) and re.fullmatch(r'[0-9a-f]{64}', e[k]) is not None for k in ('sha256', 'document_sha256'))
                    for n, e in manifest['files'].items()), 'EDITOR3D_CHECKPOINT_MANIFEST', 'Invalid manifest member.', stage='editor3d-checkpoint')
        docs, total = {}, 0
        for name, entry in manifest['files'].items():
            parts = Path(name).parts if isinstance(name, str) else ()
            safe_name = (name in ('project.json', 'revision.json') or
                         (len(parts) == 2 and parts[0] in ('scenes', 'nodes', 'assets', 'animations')
                          and parts[1].endswith('.json')))
            require(safe_name and not Path(name).is_absolute() and '\\' not in name
                    and '\0' not in name and '..' not in parts,
                    'EDITOR3D_CHECKPOINT_PATH', 'Invalid manifest path.', stage='editor3d-checkpoint')
            file_path = path / name
            for parent in file_path.parents:
                if parent == path.parent:
                    break
                require(stat.S_ISDIR(parent.lstat().st_mode), 'EDITOR3D_CHECKPOINT_PATH', 'Checkpoint path contains a symbolic link.', stage='editor3d-checkpoint')
            info = file_path.lstat()
            require(stat.S_ISREG(info.st_mode), 'EDITOR3D_CHECKPOINT_PATH', 'Checkpoint member is not a regular file.', stage='editor3d-checkpoint')
            size = info.st_size
            total += size
            require(total <= max_bytes and size <= MAX_DOCUMENT_BYTES, 'EDITOR3D_CHECKPOINT_SIZE', 'Checkpoint exceeds its byte limit.', stage='editor3d-checkpoint')
            with file_path.open('rb') as stream:
                data = stream.read(min(size, MAX_DOCUMENT_BYTES) + 1)
            require(len(data) == size, 'EDITOR3D_CHECKPOINT_BYTES', 'Checkpoint file changed while reading.', stage='editor3d-checkpoint')
            require(len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256'], 'EDITOR3D_CHECKPOINT_BYTES', 'Checkpoint file bytes changed.', stage='editor3d-checkpoint')
            value = decode_json(data, max_bytes=MAX_DOCUMENT_BYTES)
            require(contract_hash(value) == entry['document_sha256'], 'EDITOR3D_CHECKPOINT_HASH', 'Document digest changed.', stage='editor3d-checkpoint')
            docs[name] = value
    except OSError as exc:
        raise RigError('EDITOR3D_CHECKPOINT_FILE', 'Checkpoint could not be read.', stage='editor3d-checkpoint') from exc
    require('project.json' in docs and 'revision.json' in docs, 'EDITOR3D_CHECKPOINT_MANIFEST', 'Checkpoint lacks project or revision.', stage='editor3d-checkpoint')
    groups = {g: [v for n, v in docs.items() if n.startswith(g + '/')] for g in ('scenes', 'nodes', 'assets', 'animations')}
    expected_names = {'project.json', 'revision.json'} | {f'{g}/{v["id"]}.json' for g, values in groups.items() for v in values}
    require(set(docs) == expected_names, 'EDITOR3D_CHECKPOINT_MANIFEST', 'Checkpoint file layout is not exact.', stage='editor3d-checkpoint')
    project, revision = docs['project.json'], docs['revision.json']
    validate_project_bundle(project, groups['scenes'], groups['nodes'], groups['assets'], groups['animations'])
    require(revision['project_id'] == project['id'] and revision['project_sha256'] == contract_hash(project), 'EDITOR3D_CHECKPOINT_DIGEST', 'Revision and project binding differ.', stage='editor3d-checkpoint')
    return {'project': project, **groups, 'revision': revision, 'manifest': manifest}
