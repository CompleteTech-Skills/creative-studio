"""Explain whether a recorded continuity exception covers a finding.

This read-only operation does not detect structural errors, create exceptions,
or grant review authority. Caller supplied trusted authorization references
are required; names in exception records are descriptive text only.
"""
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib

from continuity_contracts import (canonical_bytes, read_reference_bytes,
                                  validate_document, verify_references)


def _same_ref(left, right):
    return canonical_bytes(left) == canonical_bytes(right)


def _time(value):
    return Fraction(value['numerator'], value['denominator'])


def _stamp(value):
    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def _scope_reasons(scope, *, project_id, query, shot_id, entity_id, at, label):
    reasons = []
    for field, expected, reason in (
        ('project_id', project_id, 'project_mismatch'),
        ('world_id', query['world_id'], 'world_mismatch'),
        ('timeline_id', query['timeline_id'], 'timeline_mismatch'),
        ('branch_id', query['branch_id'], 'branch_mismatch'),
    ):
        if scope[field] != expected:
            reasons.append(label + '_' + reason)
    if entity_id not in scope['entity_ids']:
        reasons.append(label + '_entity_mismatch')
    if shot_id not in scope['shot_ids']:
        reasons.append(label + '_shot_mismatch')
    if not (_time(scope['start']) <= at < _time(scope['end'])):
        reasons.append(label + '_time_out_of_scope')
    return reasons


def evaluate_exception(finding, rule, exception, *, project_id, shot_id, entity_id,
                       query, evaluated_at, trusted_authorizations, evidence_root):
    """Return an explanation for whether ``exception`` covers ``finding``.

    All three records and the evaluation query are validated before use. Rule,
    authorization and evidence references are checked against exact retained
    bytes under ``evidence_root``. Authorization is trusted only when the exact
    exception authorization pointer is present in ``trusted_authorizations``.
    The original validated finding is returned unchanged in ``finding``.
    """
    finding = validate_document(finding, 'issue')
    rule = validate_document(rule, 'rule')
    exception = validate_document(exception, 'exception')
    query_owner = deepcopy(finding)
    query_owner['query'] = deepcopy(query)
    query = validate_document(query_owner, 'issue')['query']
    if not all(isinstance(value, str) and value for value in (project_id, shot_id, entity_id)):
        raise ValueError('CONTINUITY_EXCEPTION: explicit project, shot and entity IDs are required')
    if not isinstance(evaluated_at, str):
        raise ValueError('CONTINUITY_EXCEPTION: explicit UTC evaluation clock is required')
    try:
        now = _stamp(evaluated_at)
    except ValueError as exc:
        raise ValueError('CONTINUITY_EXCEPTION: invalid UTC evaluation clock') from exc

    reasons = []
    rule_pointer = finding['rule']
    if (not _same_ref(rule_pointer, exception['rule']) or
            rule_pointer['id'] != rule['rule_id'] or
            rule_pointer['version'] != rule['semantic_version'] or
            rule_pointer['sha256'] != hashlib.sha256(canonical_bytes(rule)).hexdigest() or
            rule_pointer['kind'] != 'rule'):
        reasons.append('rule_reference_mismatch')
    # Even a matching in-memory rule is not authoritative if its pinned file is stale.
    try:
        retained_rule = read_reference_bytes(evidence_root, rule_pointer)
        if retained_rule != canonical_bytes(rule):
            reasons.append('rule_bytes_mismatch')
    except (OSError, ValueError):
        reasons.append('rule_bytes_unverified')

    trusted = list(trusted_authorizations)
    if not any(_same_ref(exception['authorization'], item) for item in trusted):
        reasons.append('authorization_untrusted')
    try:
        # Includes the exact authorization document and every evidence document.
        verify_references(evidence_root, exception)
    except (OSError, ValueError):
        reasons.append('authorization_or_evidence_unverified')

    at = _time(query['story_time'])
    reasons.extend(_scope_reasons(exception['scope'], project_id=project_id, query=query,
                                  shot_id=shot_id, entity_id=entity_id, at=at,
                                  label='exception'))
    reasons.extend(_scope_reasons(rule['scope'], project_id=project_id, query=query,
                                  shot_id=shot_id, entity_id=entity_id, at=at, label='rule'))
    if exception['expires_at'] is not None and now >= _stamp(exception['expires_at']):
        reasons.append('exception_expired')

    return {'applicable': not reasons, 'reasons': reasons,
            'finding': deepcopy(finding), 'exception_id': exception['exception_id'],
            'rule_id': rule['rule_id'], 'evaluated_at': evaluated_at}
