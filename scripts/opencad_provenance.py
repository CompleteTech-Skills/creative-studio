"""Read-only validation and stale detection for retained OpenCAD builds."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import re
from pathlib import Path

from asset_library import read_source_at
from asset_library_contracts import MAX_FILE_BYTES
import opencad_contracts
from rig_errors import RigError, finite_json, portable_name, require


def _records(receipt):
    """Return the uniquely validated file declarations in receipt order."""
    opencad_contracts.validate_contract(receipt)
    records = []
    if receipt['spec'] is not None:
        records.append(receipt['spec'])
    records.append(receipt['source']['file'])
    records.extend(receipt['dependencies'])
    records.extend(item['file'] for item in receipt['artifacts'])
    return records


def _settings(receipt):
    return {key: deepcopy(receipt[key]) for key in
            ('coordinates', 'parameters', 'tessellation', 'tools')}


def _read(root, record):
    """Read one declared regular file through the library's bounded reader."""
    path = Path(root) / record['path']
    try:
        _, payload = read_source_at(path, limit=min(MAX_FILE_BYTES, opencad_contracts.LIMITS['file_bytes']))
    except RigError as exc:
        if exc.report.get('code') == 'LIBRARY_SOURCE':
            try:
                path.lstat()
            except FileNotFoundError:
                return None
            except OSError:
                pass
        raise RigError('OPENCAD_FILE', 'A declared build file could not be read safely.',
                       stage='opencad', asset=record['path']) from None
    digest = hashlib.sha256(payload).hexdigest()
    return {'path': record['path'], 'bytes': len(payload), 'sha256': digest}


def snapshot_build(root, receipt):
    """Validate a receipt against its files and return a stable build snapshot."""
    records = _records(receipt)
    files = []
    for record in records:
        observed = _read(root, record)
        require(observed is not None, 'OPENCAD_MISSING', 'A declared build file is missing.',
                stage='opencad', asset=record['path'])
        require(observed['bytes'] == record['bytes'] and observed['sha256'] == record['sha256'],
                'OPENCAD_CONTENT', 'A declared build file does not match its receipt.',
                stage='opencad', asset=record['path'])
        files.append(observed)
    settings = _settings(receipt)
    return {'schema_version': 1, 'kind': 'opencad-build-snapshot', 'id': receipt['id'],
            'version': receipt['version'], 'files': files, **settings}


def status_build(root, receipt, retained_snapshot):
    """Compare current files and settings with a previously retained snapshot."""
    records = _records(receipt)
    require(isinstance(retained_snapshot, dict)
            and retained_snapshot.get('schema_version') == 1
            and retained_snapshot.get('kind') == 'opencad-build-snapshot'
            and retained_snapshot.get('id') == receipt['id']
            and retained_snapshot.get('version') == receipt['version']
            and isinstance(retained_snapshot.get('files'), list)
            and all(key in retained_snapshot for key in ('coordinates', 'parameters', 'tessellation', 'tools')),
            'OPENCAD_SNAPSHOT', 'The retained OpenCAD snapshot is invalid.', stage='opencad')
    try:
        finite_json({key: retained_snapshot[key] for key in ('coordinates', 'parameters', 'tessellation', 'tools')})
        retained_receipt = deepcopy(receipt)
        retained_receipt.update({key: deepcopy(retained_snapshot[key])
                                 for key in ('coordinates', 'parameters', 'tessellation', 'tools')})
        opencad_contracts.validate_contract(retained_receipt)
    except (RigError, TypeError, ValueError):
        raise RigError('OPENCAD_SNAPSHOT', 'Retained snapshot settings are invalid.',
                       stage='opencad') from None
    baseline = {}
    for item in retained_snapshot['files']:
        require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'},
                'OPENCAD_SNAPSHOT', 'A retained snapshot file record is invalid.', stage='opencad')
        try:
            path = portable_name(item['path'])
        except RigError:
            raise RigError('OPENCAD_SNAPSHOT', 'A retained snapshot path is unsafe.',
                           stage='opencad') from None
        require(path == item['path'], 'OPENCAD_SNAPSHOT', 'A retained snapshot path is not canonical.',
                stage='opencad')
        require(type(item['bytes']) is int and 1 <= item['bytes'] <= min(MAX_FILE_BYTES, opencad_contracts.LIMITS['file_bytes'])
                and isinstance(item['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', item['sha256']) is not None,
                'OPENCAD_SNAPSHOT', 'A retained snapshot file record is invalid.', stage='opencad', asset=path)
        require(path not in baseline, 'OPENCAD_SNAPSHOT', 'Retained snapshot paths must be unique.',
                stage='opencad', asset=path)
        baseline[path] = item
    current_paths = {item['path'] for item in records}
    missing, changed = [], []
    for record in records:
        observed = _read(root, record)
        if observed is None:
            missing.append(record['path'])
        elif baseline.get(record['path']) != observed or baseline.get(record['path']) != record:
            changed.append(record['path'])
    # A retained path removed from the receipt is a settings/declaration change.
    removed = sorted(set(baseline) - current_paths)
    current_settings = _settings(receipt)
    settings = sorted(key for key, value in current_settings.items()
                      if retained_snapshot.get(key) != value)
    findings = []
    findings.extend({'kind': 'missing', 'path': path} for path in sorted(missing))
    findings.extend({'kind': 'changed', 'path': path} for path in sorted(changed))
    findings.extend({'kind': 'changed', 'path': path} for path in removed)
    if settings:
        findings.append({'kind': 'settings', 'path': 'build.json'})
    return {'status': 'stale' if findings else 'current', 'findings': findings,
            'missing': sorted(missing), 'changed': sorted(changed + removed),
            'settings': settings}
