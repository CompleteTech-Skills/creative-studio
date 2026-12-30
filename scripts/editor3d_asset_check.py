"""Read-only readiness checks for an Editor3D asset and native closure."""
from __future__ import annotations
import hashlib
import errno
import os
from pathlib import Path
import stat
from editor3d_adapters import verify_native_reference
from editor3d_contracts import validate_contract
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, safe_path

MAX_CLOSURE_FILES = 4096
MAX_CLOSURE_BYTES = 512 * 1024 * 1024


def _read_record(record, root):
    name = record['path']
    try:
        path = safe_path(root, name, exists=True)
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise RigError('EDITOR3D_FILE', 'Not a regular file.', stage='editor3d', asset=name)
            if info.st_size != record['bytes']:
                raise RigError('EDITOR3D_BYTES', 'Byte count differs.', stage='editor3d', asset=name)
            digest, count = hashlib.sha256(), 0
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    count += len(chunk)
                    digest.update(chunk)
        finally:
            os.close(fd)
    except OSError as exc:
        raise RigError('EDITOR3D_MISSING', 'Referenced file is unavailable.', stage='editor3d', asset=name) from exc
    if count != record['bytes']:
        raise RigError('EDITOR3D_BYTES', 'Byte count differs.', stage='editor3d', asset=name)
    if digest.hexdigest() != record['sha256']:
        raise RigError('EDITOR3D_CHANGED', 'Content changed.', stage='editor3d', asset=name)
    return path


def _error_code(exc):
    return exc.report.get('code', '') if isinstance(exc, RigError) else ''


def _finding_status(exc):
    code = _error_code(exc)
    if (code in ('EDITOR3D_MISSING', 'EDITOR3D_FILE', 'MODEL3D_FILE_MISSING', 'MODEL3D_MISSING',
                 'RIG_MISSING_ASSET') or
            code == 'RIG_PAYLOAD_IO' and getattr(exc.__cause__, 'errno', None) == errno.ENOENT):
        return 'missing-bytes'
    if code in ('EDITOR3D_CHANGED', 'EDITOR3D_BYTES', 'EDITOR3D_HASH', 'MODEL3D_CHANGED',
                'MODEL3D_HASH', 'MODEL3D_SIZE'):
        return 'changed-content'
    if 'UNAVAILABLE' in code:
        return 'owner-unavailable'
    return 'invalid-document'


def check_asset(asset, root, *, max_files=MAX_CLOSURE_FILES, max_bytes=MAX_CLOSURE_BYTES):
    """Check an editor asset's native dependency closure and evidence files."""
    validate_contract(asset)
    if asset.get('kind') != 'editor3d-asset':
        raise RigError('EDITOR3D_KIND', 'Expected an editor3d-asset document.', stage='editor3d')
    root = Path(root).absolute()
    if not root.is_dir() or root.is_symlink():
        raise RigError('EDITOR3D_ROOT', 'Choose a regular asset directory.', stage='editor3d')
    if (isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1 or
            isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1):
        raise RigError('EDITOR3D_BUDGET', 'Aggregate limits must be positive integers.', stage='editor3d')
    pending = [asset['native'], *asset.get('dependencies', [])]
    visited, identities, files, findings = set(), {}, {}, []
    total_bytes = model_count = 0

    def account(record):
        nonlocal total_bytes
        name = record['path']
        pin = (record['bytes'], record['sha256'])
        if name in files:
            if files[name] != pin:
                raise RigError('EDITOR3D_PIN', 'Same path has inconsistent pins.', stage='editor3d', asset=name)
            return
        if len(files) + 1 > max_files or total_bytes + pin[0] > max_bytes:
            raise RigError('EDITOR3D_BUDGET', 'Aggregate file or byte limit exceeded.', stage='editor3d', asset=name)
        _read_record(record, root)
        files[name] = pin
        total_bytes += pin[0]

    def account_model_closure(document):
        """Pre-account every Model3D manifest and payload before its full validator runs."""
        from model3d_contracts import file_references
        seen = set()

        def visit(value, depth=0):
            key = (value.get('id'), value.get('version')) if value.get('kind') == 'model3d-asset' else None
            if key is not None and key in seen:
                return
            if depth > max_files:
                raise RigError('EDITOR3D_BUDGET', 'Model3D dependency depth exceeds the aggregate file limit.',
                               stage='editor3d', asset=value.get('id'))
            if key is not None:
                seen.add(key)
            for record in file_references(value):
                account(record)
            for dependency in value.get('dependencies', []):
                record = dependency['manifest']
                if record['media_type'] != 'application/json' or record['bytes'] > MAX_JSON_BYTES:
                    raise RigError('MODEL3D_MANIFEST', 'Dependency manifests require bounded JSON payloads.',
                                   stage='editor3d', asset=record['path'])
                account(record)
                child_path = safe_path(root, record['path'], exists=True)
                child = decode_json(child_path.read_bytes())
                if (not isinstance(child, dict) or child.get('kind') != 'model3d-asset' or
                        (child.get('id'), child.get('version')) != (dependency['id'], dependency['version'])):
                    raise RigError('MODEL3D_REFERENCE', 'Dependency manifest does not match its exact asset identity.',
                                   stage='editor3d', asset=record['path'])
                visit(child, depth + 1)

        visit(document)

    while pending:
        ref = pending.pop(0)
        key = (ref['owner'], ref['id'], ref['version'], ref['file']['path'], ref['file']['sha256'])
        if key in visited:
            continue
        visited.add(key)
        name = ref['file']['path']
        if len(visited) > max_files:
            findings.append({'status': 'invalid-document', 'reference': name, 'message': 'Reference limit exceeded.'})
            break
        try:
            pin = (ref['file']['bytes'], ref['file']['sha256'])
            identity = (ref['owner'], ref['id'], ref['version'])
            if identity in identities and identities[identity] != pin:
                raise RigError('EDITOR3D_PIN', 'Same native identity has inconsistent pins.',
                               stage='editor3d', asset=name)
            identities[identity] = pin
            if name in files and files[name] != pin:
                raise RigError('EDITOR3D_PIN', 'Same path has inconsistent pins.', stage='editor3d', asset=name)
            account(ref['file'])
            path = safe_path(root, name, exists=True)
            result = verify_native_reference(ref, root)
            document = decode_json(path.read_bytes())
            pending.extend(item for item in document.get('dependencies', [])
                           if isinstance(item, dict) and 'owner' in item)
            if ref['owner'] == 'model3d' and ref['native_kind'] == 'model3d-asset':
                from model3d_validation import validate_file
                account_model_closure(document)
                validate_file(path, root)
                model_count += 1
            findings.append({'status': 'available', 'reference': name, 'owner': ref['owner'],
                             'result': result['status']})
        except RigError as exc:
            affected = exc.report.get('asset') or name
            findings.append({'status': _finding_status(exc), 'reference': affected,
                             'owner': ref['owner'], 'message': str(exc)})
    evidence = [('thumbnail', item) for item in asset.get('thumbnails', [])]
    lic = asset.get('license', {}).get('evidence')
    if lic:
        evidence.append(('license-evidence', lic))
    for category, record in evidence:
        name = record['path']
        pin = (record['bytes'], record['sha256'])
        if name in files and files[name] != pin:
            findings.append({'status': 'invalid-document', 'reference': name, 'evidence': category,
                             'message': 'Same path has inconsistent pins.'})
            continue
        try:
            account(record)
            findings.append({'status': 'available', 'reference': name, 'evidence': category})
        except RigError as exc:
            findings.append({'status': _finding_status(exc), 'reference': exc.report.get('asset') or name,
                             'evidence': category, 'message': str(exc)})
    return {'status': 'ready' if all(f['status'] == 'available' for f in findings) else 'not-ready',
            'asset_id': asset['id'], 'findings': findings, 'unique_files': len(files),
            'unique_bytes': total_bytes, 'model3d_payloads_validated': model_count,
            'saved_validation_status_ignored': asset['validation_status']}
