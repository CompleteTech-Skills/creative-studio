"""Deterministic, non-persistent preflight for a targeted shot reference edit."""
from __future__ import annotations

from copy import deepcopy
import json

from director_contracts import validate_document
from rig_errors import RigError, object_hash


def _fail(code, message):
    raise RigError('DIRECTOR_REVISION_' + code, message, stage='director-revision')


def _read(reader, ref):
    value = reader(ref)
    if isinstance(value, (bytes, bytearray)):
        try:
            value = json.loads(value.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RigError('DIRECTOR_REVISION_REFERENCE', 'Pinned artifact is not valid JSON.', stage='director-revision') from exc
    return value


def _constraint_blocks(constraints, field, new):
    if isinstance(constraints, dict):
        if field not in constraints:
            # Unresolved constraints cannot be silently treated as permission.
            return any(isinstance(value, dict) and
                       (value.get('resolved') is False or value.get('unresolved') is True)
                       for value in constraints.values())
        expected = constraints[field]
        if isinstance(expected, dict):
            if expected.get('resolved') is False or expected.get('unresolved') is True:
                return True
            if expected.get('protected') is True or expected.get('locked') is True:
                return True
            if 'value' in expected:
                return expected['value'] != new
            return True
        return expected != new
    if not isinstance(constraints, (list, tuple)):
        _fail('CONSTRAINT', 'Frozen constraints must be a mapping or a sequence.')
    for item in constraints:
        if isinstance(item, dict) and item.get('field') == field:
            if ('value' in item and item['value'] != new) or item.get('protected') is True:
                return True
        elif isinstance(item, str) and item.strip().lower() in (field, 'protect ' + field, 'freeze ' + field):
            return True
    return False


def _intervals(plan, index):
    shot = plan['shots'][index]
    intervals = [{'start_frame': shot['start_frame'], 'end_frame': shot['end_frame']}]
    if index > 0 and shot['transition']['kind'] == 'dissolve' and shot['transition']['overlap_frames']:
        intervals.append({'start_frame': shot['start_frame'],
                          'end_frame': shot['start_frame'] + shot['transition']['overlap_frames']})
    if index + 1 < len(plan['shots']):
        following = plan['shots'][index + 1]
        if following['transition']['kind'] == 'dissolve' and following['transition']['overlap_frames']:
            intervals.append({'start_frame': shot['end_frame'] - following['transition']['overlap_frames'],
                              'end_frame': shot['end_frame']})
    return sorted(intervals, key=lambda item: (item['start_frame'], item['end_frame']))


def preview_revision(plan, *, expected_plan_hash, shot_id, replacement, constraints, artifact_reader):
    """Preview a targeted camera or lighting reference edit; never persists it.

    ``plan`` and ``replacement`` are pinned artifact references. The reader
    verifies exact bytes and returns the referenced document or its bytes.
    """
    if not isinstance(plan, dict) or not isinstance(replacement, dict) or not callable(artifact_reader):
        _fail('REFERENCE', 'Pinned plan and replacement references and an artifact reader are required.')
    if plan.get('kind') != 'director-shot-plan':
        _fail('KIND', 'The source reference must identify a Director shot plan.')
    if expected_plan_hash != plan.get('sha256'):
        _fail('STALE', 'Expected plan hash does not match the pinned shot plan.')
    original = _read(artifact_reader, plan)
    if not isinstance(original, dict):
        _fail('REFERENCE', 'Pinned shot plan is not a JSON document.')
    validate_document(original)
    if (original.get('kind') != 'director-shot-plan' or
            original.get('id') != plan.get('artifact_id') or
            original.get('semantic_version') != plan.get('semantic_version')):
        _fail('REFERENCE', 'Shot plan identity, kind or version differs from its pinned reference.')
    candidate = deepcopy(original)
    matches = [i for i, shot in enumerate(candidate['shots']) if shot['id'] == shot_id]
    if len(matches) != 1:
        _fail('SHOT', 'Shot ID is absent or ambiguous in the plan.')
    index = matches[0]
    shot = candidate['shots'][index]
    replacement_kind = str(replacement.get('kind', '')).lower()
    if replacement_kind in ('camera', 'director-camera', 'camera3d-camera'):
        field = 'camera'
    elif replacement_kind in ('light', 'director-light', 'lighting', 'director-lighting', 'lookdev-lighting'):
        field = 'lighting'
    else:
        _fail('KIND', 'Replacement must be a camera or lighting artifact.')
    before = deepcopy(shot[field])
    _read(artifact_reader, before)
    _read(artifact_reader, replacement)
    if before == replacement:
        return {'candidate': candidate,
                'comparison': {'shot_id': shot_id, 'field': field, 'before': before,
                               'after': deepcopy(replacement), 'before_plan_hash': expected_plan_hash,
                               'after_plan_hash': expected_plan_hash},
                'affected_intervals': []}
    if _constraint_blocks(constraints, field, replacement):
        _fail('CONSTRAINT', 'Frozen constraints protect the requested shot field.')
    shot[field] = deepcopy(replacement)
    shot['review'] = 'stale'
    validate_document(candidate)
    return {'candidate': candidate,
            'comparison': {'shot_id': shot_id, 'field': field, 'before': before,
                           'after': deepcopy(replacement), 'before_plan_hash': expected_plan_hash,
                           'after_plan_hash': object_hash(candidate)},
            'affected_intervals': _intervals(candidate, index)}
