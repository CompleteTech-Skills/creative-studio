"""Read-only continuity view over the native production review ledger."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import continuity_contracts as contracts
import production_workflow

MAX_REQUEST_BYTES = 8 * 1024 * 1024


def _validate(kind, value):
    from jsonschema import Draft202012Validator
    contracts.canonical_bytes(value)
    schema = {'$defs': contracts.definitions(), '$ref': '#/$defs/' + kind}
    if next(Draft202012Validator(schema).iter_errors(value), None) is not None:
        raise ValueError('invalid continuity ' + kind + ' value')


def _ref_digest(root, ref):
    data = contracts.read_reference_bytes(root, ref, limit=MAX_REQUEST_BYTES)
    return hashlib.sha256(data).hexdigest(), len(data)


def evaluate(root, target, scope, subject, dimensions):
    """Evaluate requested dimensions against exact native receipt history.

    Each dimension maps to ``{"dependencies": [ref, ...], "inspected":
    [ref, ...]}``; refs use the continuity contract's id/version/path/hash/kind
    shape. Caller supplied reviewer labels are not accepted.
    """
    _validate('scope', deepcopy(scope))
    _validate('ref', deepcopy(subject))
    if not isinstance(dimensions, dict) or not dimensions:
        raise ValueError('at least one continuity review dimension is required')
    if len(contracts.canonical_bytes(dimensions)) > MAX_REQUEST_BYTES:
        raise ValueError('continuity review request exceeds byte bound')

    native = production_workflow.review_status(root, target)
    bundle = production_workflow._bundle(root, verify_hashes=False)
    if scope.get('project_id') != bundle['project']['id']:
        raise ValueError('continuity scope project does not match native project')
    if target['kind'] == 'shot':
        if target['shot_id'] not in scope.get('shot_ids', []):
            raise ValueError('continuity scope does not include the native shot')
        _, native_shot = production_workflow._shot(bundle, target['scene_id'], target['shot_id'])
        native_entities = {instance['character'].split('@', 1)[0] for instance in native_shot['instances']}
        if not native_entities.intersection(scope.get('entity_ids', [])):
            raise ValueError('continuity scope does not include a native shot entity')
    elif target['kind'] in ('character', 'component'):
        if target['character_id'] not in scope.get('entity_ids', []):
            raise ValueError('continuity scope does not include the native character')
    elif target['kind'] == 'clip':
        clip_key = target['clip_id'] + '@' + target['version']
        clip = bundle['clips'].get(clip_key)
        if clip is None or clip['character'].split('@', 1)[0] not in scope.get('entity_ids', []):
            raise ValueError('continuity scope does not include the native clip entity')
    state = production_workflow._state(Path(root).resolve(), bundle)
    target_key = production_workflow._target_key(target)
    result = {}
    verified = {}
    read_total = 0

    def verify_ref(ref):
        nonlocal read_total
        key = (ref['path'], ref['sha256'])
        if key not in verified:
            _, size = _ref_digest(root, ref)
            read_total += size
            if read_total > contracts.MAX_DEPENDENCY_BYTES:
                raise ValueError('continuity evidence exceeds aggregate byte bound')
            verified[key] = True
        return True

    for name, request in dimensions.items():
        if name not in native['dimensions']:
            raise ValueError('requested dimension is not supported by native target')
        if not isinstance(request, dict) or set(request) != {'dependencies', 'inspected'}:
            raise ValueError('each dimension requires dependencies and inspected refs')
        if any(not isinstance(request[key], list) for key in ('dependencies', 'inspected')):
            raise ValueError('dimension refs must be lists')
        dependencies, inspected = request['dependencies'], request['inspected']
        if not dependencies or not inspected:
            raise ValueError('each requested dimension needs versioned dependencies and inspected evidence')
        for ref in [*dependencies, *inspected]:
            _validate('ref', deepcopy(ref))

        records = [record for record in state['reviews']
                   if production_workflow._target_key(record['receipt']['target']) == target_key
                   and name in record['receipt']['dimensions']]
        current = records[-1] if records else None
        status = native['dimensions'][name]
        receipt = current['receipt'] if current else None
        subject_key = (subject['path'], subject['sha256'], subject['version'], subject['id'], subject['kind'])
        requested_refs = [*dependencies, *inspected]
        if not any((ref['path'], ref['sha256'], ref['version'], ref['id'], ref['kind']) == subject_key
                   for ref in requested_refs):
            raise ValueError('continuity subject must be bound by each requested dimension')
        known = {(e['path'], e['sha256']) for e in
                 receipt['dimensions'][name]['evidence']} if receipt else set()
        native_current = production_workflow._target_dependencies(root, bundle, target)
        dimension_current = production_workflow._dimension_dependencies(native_current, name)
        if dimension_current.get('file:' + subject['path']) != subject['sha256'] and \
                (subject['path'], subject['sha256']) not in known:
            raise ValueError('continuity subject is not bound by current native bytes or receipt evidence')
        missing, changed = [], []
        for ref in inspected:
            try:
                verify_ref(ref)
            except (OSError, ValueError) as exc:
                if isinstance(exc, FileNotFoundError) or isinstance(exc.__cause__, FileNotFoundError):
                    missing.append(ref['path'])
                elif isinstance(exc, OSError):
                    missing.append(ref['path'])
                else:
                    changed.append(ref['path'])
                continue
            if (ref['path'], ref['sha256']) not in known:
                missing.append(ref['path'])
        # Native evidence staleness is scoped to evidence the caller actually
        # binds for this dimension. Other native dimensions retain their own status.
        native_changed = [item for item in status.get('changed_dependencies', [])
                          if not item.startswith('evidence:')]
        requested_paths = {ref['path'] for ref in inspected}
        native_evidence_changed = [item.removeprefix('evidence:') for item in
                                   status.get('changed_dependencies', [])
                                   if item.startswith('evidence:') and
                                   item.removeprefix('evidence:') in requested_paths]
        changed.extend(native_evidence_changed)
        stale_dependencies = sorted(set(native_changed))
        for ref in dependencies:
            try:
                verify_ref(ref)
            except (OSError, ValueError):
                stale_dependencies.append(ref['path'])
                continue
            key = 'file:' + ref['path']
            evidence_bound = (ref['path'], ref['sha256']) in known
            if dimension_current.get(key) != ref['sha256'] and not evidence_bound:
                stale_dependencies.append(ref['path'])
        stale_dependencies = sorted(set(stale_dependencies))
        stale = bool(changed or stale_dependencies or missing or not current)
        verdict = receipt['dimensions'][name]['verdict'] if receipt else 'unreviewed'
        reviewer = receipt.get('reviewer', {}) if receipt else {}
        superseded_evidence = [
            {'receipt_sha256': old['sha256'],
             'verdict': old['receipt']['dimensions'][name]['verdict'],
             'path': evidence['path'], 'sha256': evidence['sha256'],
             'method': evidence['method']}
            for old in records[:-1]
            for evidence in old['receipt']['dimensions'][name]['evidence']]
        effective_status = 'stale' if stale else verdict
        result[name] = {
            'status': effective_status,
            'reviewer_kind': reviewer.get('kind'),
            'native_receipt_sha256': current.get('sha256') if current else None,
            'missing_evidence': sorted(set(missing)),
            'changed_evidence': sorted(set(changed)),
            'superseded_count': max(0, len(records) - 1),
            'superseded_evidence': superseded_evidence,
            'evidence_methods': sorted({e['method'] for e in
                receipt['dimensions'][name]['evidence']}) if receipt else [],
            'automated_evidence': [
                {'path': e['path'], 'sha256': e['sha256'], 'method': e['method']}
                for e in receipt['dimensions'][name]['evidence']
                if e['method'] == 'automated_check'] if receipt else [],
            'stale_dependencies': stale_dependencies,
            'human_review': bool(current and reviewer.get('kind') == 'human'),
            'production_art_acceptance': bool(current and not stale and verdict == 'pass'
                and not receipt.get('fixture') and reviewer.get('kind') in ('human', 'assistant')),
            'synthetic_gate_only': bool(current and reviewer.get('kind') == 'synthetic'),
        }
    return {'target': deepcopy(target), 'scope': deepcopy(scope), 'subject': deepcopy(subject),
            'dimensions': result,
            'current_pass': all(item['status'] == 'pass' for item in result.values()),
            'production_art_acceptance': all(item['production_art_acceptance'] for item in result.values()),
            'history_count': native['history_count']}
