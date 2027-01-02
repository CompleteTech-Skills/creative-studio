"""Deterministic set-fact evaluator for continuity narrative replay.

Consumes ordered events from ``continuity_events.order_events``, validates a
starting ``continuity-narrative-state`` document and exact payload references,
and returns a new reloadable ``continuity-narrative-state`` without mutating
inputs or maintaining an alternate timeline store.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
import re

from continuity_contracts import (
    MAX_BYTES,
    definitions,
    read_reference_bytes,
    validate_document,
)
from continuity_events import order_events
from rig_errors import decode_json

PAYLOAD_KIND = 'continuity-set-fact'
PAYLOAD_VERSION = '1.0.0'
VALID_SCOPES = frozenset({'global', 'world', 'scene', 'character', 'temporary'})
VALID_BOUNDARIES = frozenset({'before', 'after', 'terminal'})
_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')
_ALLOWED_PAYLOAD_KEYS = frozenset({
    'schema_version',
    'kind',
    'scope',
    'fact_id',
    'value',
    'unset',
    'evidence',
    'causes',
    'scene_id',
    'character_id',
    'expires_at',
})


def _check_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f'CONTINUITY_FACT_ID: invalid {label}')
    return value


def _check_rational(value: object, label: str) -> Fraction:
    if not isinstance(value, dict) or set(value) != {'numerator', 'denominator'}:
        raise ValueError(f'CONTINUITY_TIME: invalid {label}')
    numerator, denominator = value['numerator'], value['denominator']
    if (isinstance(numerator, bool) or not isinstance(numerator, int)
            or isinstance(denominator, bool) or not isinstance(denominator, int)
            or denominator <= 0):
        raise ValueError(f'CONTINUITY_TIME: invalid {label}')
    if math.gcd(numerator, denominator) != 1:
        raise ValueError(f'CONTINUITY_TIME: {label} must be reduced')
    return Fraction(numerator, denominator)


def _validate_query(query: object) -> tuple[dict, Fraction]:
    if not isinstance(query, dict):
        raise ValueError('CONTINUITY_QUERY: query must be an object')
    from jsonschema import Draft202012Validator
    schema = {'$defs': definitions(), '$ref': '#/$defs/query'}
    errors = sorted(Draft202012Validator(schema).iter_errors(query), key=lambda e: str(list(e.path)))
    if errors:
        raise ValueError(f'CONTINUITY_QUERY: {list(errors[0].path)}: {errors[0].message}')
    validated = deepcopy(query)
    story_time = _check_rational(validated['story_time'], 'query.story_time')
    _check_rational(validated['presentation_time'], 'query.presentation_time')
    return validated, story_time


def _validate_ref(item: object, label: str) -> dict:
    from jsonschema import Draft202012Validator
    schema = {'$defs': definitions(), '$ref': '#/$defs/ref'}
    errors = sorted(Draft202012Validator(schema).iter_errors(item), key=lambda e: str(list(e.path)))
    if errors:
        raise ValueError(f'CONTINUITY_REFERENCE: invalid {label}: {errors[0].message}')
    return deepcopy(item)


def canonical_fact_id(
    scope: str,
    fact_id: str,
    *,
    world_id: str | None = None,
    scene_id: str | None = None,
    character_id: str | None = None,
) -> str:
    """Build the canonical scoped fact ID stored inside narrative-state."""
    if scope not in VALID_SCOPES:
        raise ValueError(f'CONTINUITY_FACT_SCOPE: unsupported scope {scope!r}')
    fact_id = _check_id(fact_id, 'fact_id')
    if scope == 'global':
        result = f'global:{fact_id}'
    elif scope == 'world':
        result = f'world:{_check_id(world_id, "world_id")}:{fact_id}'
    elif scope == 'scene':
        result = f'scene:{_check_id(scene_id, "scene_id")}:{fact_id}'
    elif scope == 'character':
        result = f'character:{_check_id(character_id, "character_id")}:{fact_id}'
    else:
        result = f'temporary:{fact_id}'
    if len(result) > 128:
        raise ValueError(f'CONTINUITY_FACT_ID: canonical ID exceeds 128 characters: {result}')
    return result


def lookup_fact(state: dict, fact_id: str) -> tuple[str, object, tuple[dict, ...]]:
    """Look up a fact while distinguishing unknown, explicit null, and false.

    Returns ``('unknown', None, ())`` if absent, ``('null', None, evidence)``
    if present with JSON ``null``, or ``('known', value, evidence)`` otherwise.
    """
    for item in state.get('facts', ()):
        if item.get('id') == fact_id:
            evidence = tuple(deepcopy(item.get('evidence', ())))
            if item['value'] is None:
                return ('null', None, evidence)
            return ('known', item['value'], evidence)
    return ('unknown', None, ())


def _validate_payload(payload: object, *, world_id: str, event_id: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError(f'CONTINUITY_PAYLOAD: payload for {event_id} must be an object')
    unknown_keys = set(payload) - _ALLOWED_PAYLOAD_KEYS
    if unknown_keys:
        raise ValueError(
            f'CONTINUITY_PAYLOAD: unsupported fields for {event_id}: '
            + ', '.join(sorted(unknown_keys))
        )
    if payload.get('schema_version') != PAYLOAD_VERSION:
        raise ValueError(f'CONTINUITY_PAYLOAD: unsupported schema_version for {event_id}')
    if payload.get('kind') != PAYLOAD_KIND:
        raise ValueError(f'CONTINUITY_PAYLOAD: expected kind {PAYLOAD_KIND!r} for {event_id}')

    scope = payload.get('scope')
    if scope not in VALID_SCOPES:
        raise ValueError(f'CONTINUITY_FACT_SCOPE: unsupported scope {scope!r} for {event_id}')

    character_id = payload.get('character_id')
    if scope == 'character':
        character_id = _check_id(character_id, 'character_id')
    elif character_id is not None:
        raise ValueError(f'CONTINUITY_FACT_SCOPE: character_id only allowed for character scope in {event_id}')

    scene_id = payload.get('scene_id')
    if scope == 'scene':
        scene_id = _check_id(scene_id, 'scene_id')
    elif scope == 'temporary' and scene_id is not None:
        scene_id = _check_id(scene_id, 'scene_id')
    elif scene_id is not None:
        raise ValueError(f'CONTINUITY_FACT_SCOPE: scene_id not allowed for scope {scope!r} in {event_id}')

    expires_at = None
    if 'expires_at' in payload and payload['expires_at'] is not None:
        if scope not in ('temporary', 'scene'):
            raise ValueError(f'CONTINUITY_FACT_SCOPE: expires_at only allowed for temporary/scene scope in {event_id}')
        expires_at = _check_rational(payload['expires_at'], f'expires_at for {event_id}')

    unset = payload.get('unset', False)
    if not isinstance(unset, bool):
        raise ValueError(f'CONTINUITY_PAYLOAD: unset must be boolean for {event_id}')
    if unset:
        if 'value' in payload and payload['value'] is not None:
            raise ValueError(f'CONTINUITY_PAYLOAD: unset fact cannot carry a non-null value for {event_id}')
        value = None
    else:
        if 'value' not in payload:
            raise ValueError(f'CONTINUITY_PAYLOAD: missing value for {event_id}')
        value = payload['value']
        if isinstance(value, (dict, list)):
            raise ValueError(f'CONTINUITY_PAYLOAD: fact value must be scalar or null for {event_id}')
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'CONTINUITY_PAYLOAD: non-finite number for {event_id}')
        if not (value is None or isinstance(value, (str, bool, int, float))):
            raise ValueError(f'CONTINUITY_PAYLOAD: unsupported value type for {event_id}')

    raw_evidence = payload.get('evidence', [])
    if not isinstance(raw_evidence, list) or len(raw_evidence) > 64:
        raise ValueError(f'CONTINUITY_PAYLOAD: invalid evidence list for {event_id}')
    evidence = [_validate_ref(item, f'evidence for {event_id}') for item in raw_evidence]

    raw_causes = payload.get('causes', [])
    if not isinstance(raw_causes, list) or len(raw_causes) > 256:
        raise ValueError(f'CONTINUITY_PAYLOAD: invalid causes list for {event_id}')
    causes = [_check_id(cid, f'cause in {event_id}') for cid in raw_causes]

    fid = canonical_fact_id(
        scope,
        payload.get('fact_id'),
        world_id=world_id,
        scene_id=scene_id,
        character_id=character_id,
    )
    return {
        'id': fid,
        'scope': scope,
        'scene_id': scene_id,
        'character_id': character_id,
        'expires_at': expires_at,
        'unset': unset,
        'value': value,
        'evidence': evidence,
        'causes': causes,
    }


def _dedupe_refs(refs: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for item in refs:
        key = (item['path'].casefold(), item['sha256'])
        if key not in seen:
            seen.add(key)
            result.append(deepcopy(item))
    return result


def _is_expired(expires_at: Fraction | None, query_time: Fraction, boundary: str) -> bool:
    if expires_at is None:
        return False
    return expires_at < query_time or (expires_at == query_time and boundary != 'before')


def _boundary_rank(boundary: str) -> int:
    return {'before': 0, 'after': 1, 'terminal': 2}[boundary]


def replay_narrative_facts(
    state: dict,
    events,
    root: str | Path,
    *,
    query: dict,
    active_scene: str | None = None,
    max_events: int = 100000,
) -> dict:
    """Apply admitted ``set-fact`` events to a validated narrative-state.

    Validates ``state``, ``query``, event ordering (via
    ``continuity_events.order_events``), and every inspected payload SHA-256
    before producing a new reloadable ``continuity-narrative-state``. Inputs
    are never mutated, and errors leave no partial state behind.
    """
    working_state = validate_document(state, 'narrative-state')
    target_query, target_time = _validate_query(query)
    if active_scene is not None:
        active_scene = _check_id(active_scene, 'active_scene')

    prev_query = working_state['query']
    for key in ('world_id', 'timeline_id', 'branch_id'):
        if target_query[key] != prev_query[key]:
            raise ValueError(
                f'CONTINUITY_SCOPE: query {key} {target_query[key]!r} disagrees '
                f'with state {key} {prev_query[key]!r}'
            )
    prev_time = _check_rational(prev_query['story_time'], 'state.query.story_time')
    if target_time < prev_time or (
        target_time == prev_time
        and _boundary_rank(target_query['boundary']) < _boundary_rank(prev_query['boundary'])
    ):
        raise ValueError('CONTINUITY_TIME: target query precedes saved state query')

    root_path = Path(root)
    event_list = list(events)
    ordered = order_events(
        event_list,
        world_id=target_query['world_id'],
        timeline_id=target_query['timeline_id'],
        branch_id=target_query['branch_id'],
        story_time=target_query['story_time'],
        boundary=target_query['boundary'],
        max_events=max_events,
    )

    facts_by_id = {item['id']: deepcopy(item) for item in working_state['facts']}
    completed_events = list(working_state['completed_events'])
    completed_set = set(completed_events)
    source_events = list(working_state['source_events'])
    source_by_path = {item['path'].casefold(): item for item in source_events}

    # Track lifecycle metadata (latest expiry / scene ownership) across all
    # ordered set-fact events so replay from saved state matches full replay.
    lifecycle: dict[str, dict] = {}
    seen_event_ids: set[str] = set()
    staged_updates: list[tuple[dict, dict]] = []

    for record in ordered:
        event_id = record['event_id']
        if record.get('event_type') != 'set-fact':
            seen_event_ids.add(event_id)
            continue

        validated_event = validate_document(record, 'event')
        payload_ref = validated_event['payload']
        path_key = payload_ref['path'].casefold()
        existing_source = source_by_path.get(path_key)
        if existing_source is not None and existing_source['sha256'] != payload_ref['sha256']:
            raise ValueError(
                f'CONTINUITY_EVENT_CONFLICT: payload mismatch for event {event_id}'
            )

        raw_payload = read_reference_bytes(root_path, payload_ref, limit=MAX_BYTES)
        parsed = _validate_payload(
            decode_json(raw_payload),
            world_id=target_query['world_id'],
            event_id=event_id,
        )

        # Causes must reference already-seen in-scope events (no missing causes).
        for cause_id in parsed['causes']:
            if cause_id not in seen_event_ids and cause_id not in completed_set:
                raise ValueError(
                    f'CONTINUITY_CAUSE_MISSING: {event_id} cites unknown cause {cause_id}'
                )

        lifecycle[parsed['id']] = {
            'scope': parsed['scope'],
            'scene_id': parsed['scene_id'],
            'expires_at': parsed['expires_at'],
        }
        if event_id not in completed_set:
            staged_updates.append((validated_event, parsed))
        seen_event_ids.add(event_id)

    # All validation and payload verification succeeded; commit atomically to
    # the new state copy.
    for validated_event, parsed in staged_updates:
        fid = parsed['id']
        if parsed['unset']:
            facts_by_id.pop(fid, None)
        else:
            combined_evidence = _dedupe_refs(
                list(parsed['evidence']) + [validated_event['payload']]
            )
            if len(combined_evidence) > 64:
                raise ValueError(
                    f'CONTINUITY_LIMIT: fact {fid} exceeds maximum of 64 evidence references'
                )
            facts_by_id[fid] = {
                'id': fid,
                'value': parsed['value'],
                'evidence': combined_evidence,
            }
        completed_events.append(validated_event['event_id'])
        completed_set.add(validated_event['event_id'])
        source_events.append(deepcopy(validated_event['payload']))
        source_by_path[validated_event['payload']['path'].casefold()] = validated_event['payload']

    # End temporary or scene-local facts at their declared boundaries.
    for fid, meta in lifecycle.items():
        if _is_expired(meta['expires_at'], target_time, target_query['boundary']):
            facts_by_id.pop(fid, None)
        elif (active_scene is not None
              and meta['scope'] in ('scene', 'temporary')
              and meta['scene_id'] is not None
              and meta['scene_id'] != active_scene):
            facts_by_id.pop(fid, None)

    next_state = {
        'schema_version': '1.0.0',
        'kind': 'continuity-narrative-state',
        'query': target_query,
        'facts': [facts_by_id[fid] for fid in sorted(facts_by_id)],
        'completed_events': completed_events,
        'source_events': _dedupe_refs(source_events),
    }
    return validate_document(next_state, 'narrative-state')
