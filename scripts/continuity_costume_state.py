"""Resolve and compare one persistent-character costume boundary.

This is a small evidence-backed operation, not a timeline evaluator. It reads
immutable documents through continuity_contracts and uses the identity
registry when supplied to bind identities and resolved revision pins.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

from continuity_contracts import (decode_json, read_reference_bytes, validate_document,
                                  verify_references)


def _load_ref(root, pointer, kind, *, verify_dependencies=True):
    if not isinstance(pointer, dict) or pointer.get('kind') != kind:
        raise ValueError(f'CONTINUITY_REFERENCE: expected exact {kind} reference')
    document = validate_document(decode_json(read_reference_bytes(root, pointer)), kind)
    document_id = (document.get('identity_id') if kind == 'identity' else
                   document.get('id') if kind == 'costume' else
                   document.get('state', {}).get('entity_id'))
    if pointer['id'] != document_id or pointer['version'] != document.get('semantic_version', '1.0.0'):
        raise ValueError(f'CONTINUITY_REFERENCE: {kind} pointer disagrees with document')
    if verify_dependencies:
        verify_references(root, document)
    return document


def _time(value):
    return Fraction(value['numerator'], value['denominator'])


def _check_scope(costume, state, *, shot_id=None):
    scope = costume['scope']
    query = state['state']['query']
    for field in ('world_id', 'timeline_id', 'branch_id'):
        if query[field] != scope[field]:
            raise ValueError(f'CONTINUITY_SCOPE: costume {field} does not apply')
    if state['state']['entity_id'] not in scope['entity_ids']:
        raise ValueError('CONTINUITY_SCOPE: costume does not include this entity')
    if shot_id is not None and shot_id not in scope['shot_ids']:
        raise ValueError('CONTINUITY_SCOPE: costume scope does not include this shot')
    story_time = _time(query['story_time'])
    if not (_time(scope['start']) <= story_time < _time(scope['end'])):
        raise ValueError('CONTINUITY_SCOPE: costume is outside its story-time interval')


def _identity(root, identity_ref, registry):
    # Costume membership is checked against this exact identity document, while
    # each selected costume's own complete dependency closure is checked below.
    document = _load_ref(root, identity_ref, 'identity', verify_dependencies=False)
    if registry is not None:
        stored = registry.identity(document['identity_id'])['document']
        if stored != document:
            raise ValueError('CONTINUITY_REFERENCE: identity differs from identity registry')
    return document


def _costume(root, costume_ref, identity, *, shot_id=None, state=None):
    if costume_ref is None:
        return None
    costume = _load_ref(root, costume_ref, 'costume')
    if costume['identity_id'] != identity['identity_id']:
        raise ValueError('CONTINUITY_IDENTITY: costume belongs to another identity')
    if costume_ref not in identity['approved_costumes']:
        raise ValueError('CONTINUITY_IDENTITY: costume is not a member of the identity registry')
    if costume['approval'] != 'approved':
        raise ValueError('CONTINUITY_APPROVAL: costume approval is not approved')
    if state is not None:
        _check_scope(costume, state, shot_id=shot_id)
    return costume


def resolve_state(asset_root, state_ref, identity_ref, *, entity_id=None, query=None,
                  registry=None, shot_id=None):
    """Load and verify one character-state document and its exact dependencies."""
    state = _load_ref(asset_root, state_ref, 'character-state')
    if entity_id is not None and state['state']['entity_id'] != entity_id:
        raise ValueError('CONTINUITY_IDENTITY: character state has another entity')
    if query is not None and state['state']['query'] != query:
        raise ValueError('CONTINUITY_REFERENCE: character state query does not match')
    identity = _identity(asset_root, identity_ref, registry)
    if state['revision']['identity_id'] != identity['identity_id']:
        raise ValueError('CONTINUITY_IDENTITY: revision pin belongs to another identity')
    if registry is not None:
        revision = registry.revision(state['revision']['revision_id'])
        if revision['sha256'] != state['revision']['sha256'] or revision['document']['identity_id'] != identity['identity_id']:
            raise ValueError('CONTINUITY_REFERENCE: revision pin is not the exact retained identity revision')
    _costume(asset_root, state['costume'], identity, shot_id=shot_id, state=state)
    return deepcopy(state)


def advance_costume_state(asset_root, previous_state, next_state, identity_ref,
                          set_costume_event=None, *, registry=None, shot_id=None):
    """Return a detached next state and classification for exactly one boundary.

    ``set_costume_event`` is supplied context for this boundary only. No event
    lookup, replay, approval storage, or scene-name inference is performed.
    """
    previous = validate_document(deepcopy(previous_state), 'character-state')
    following = validate_document(deepcopy(next_state), 'character-state')
    identity = _identity(asset_root, identity_ref, registry)
    entity = previous['state']['entity_id']
    if following['state']['entity_id'] != entity:
        raise ValueError('CONTINUITY_IDENTITY: boundary states use different entities')
    if previous['revision']['identity_id'] != identity['identity_id'] or following['revision']['identity_id'] != identity['identity_id']:
        raise ValueError('CONTINUITY_IDENTITY: state revision belongs to another identity')
    # Verify state-owned native references separately; costume pointers are
    # resolved below so their absent exact bytes can be classified distinctly.
    previous_native = deepcopy(previous); previous_native['costume'] = None
    following_native = deepcopy(following); following_native['costume'] = None
    verify_references(asset_root, previous_native)
    verify_references(asset_root, following_native)
    if _time(following['state']['query']['story_time']) < _time(previous['state']['query']['story_time']):
        raise ValueError('CONTINUITY_SCOPE: boundary states are not consecutive in story time')
    old_ref, new_ref = previous['costume'], following['costume']
    # A missing or byte-stale costume document is missing evidence. Once the
    # document itself is pinned, stale nested accessory/material bytes are hard
    # integrity errors and must not be downgraded to an evidence classification.
    if isinstance(new_ref, dict):
        try:
            read_reference_bytes(asset_root, new_ref)
        except FileNotFoundError:
            return {'state': deepcopy(following), 'classification': 'missing-evidence'}
        except ValueError as exc:
            if 'HASH' in str(exc):
                return {'state': deepcopy(following), 'classification': 'missing-evidence'}
            raise
    old = _costume(asset_root, old_ref, identity, shot_id=shot_id, state=previous)
    new = _costume(asset_root, new_ref, identity, shot_id=shot_id, state=following)
    if old_ref == new_ref:
        classification = 'inherited'
    elif new_ref is None:
        classification = 'unexplained-reset'
    else:
        if set_costume_event is None:
            raise ValueError('CONTINUITY_EVENT: changed costume requires supplied set-costume event')
        event = validate_document(deepcopy(set_costume_event), 'event')
        q = following['state']['query']
        if (event['event_type'] != 'set-costume' or event['world_id'] != q['world_id']
                or event['timeline_id'] != q['timeline_id'] or event['branch_id'] != q['branch_id']
                or entity not in event['entity_ids'] or event['story_time'] != q['story_time']
                or event['presentation_time'] != q['presentation_time']
                or event['payload'] != new_ref):
            raise ValueError('CONTINUITY_EVENT: supplied event does not authorize this boundary costume')
        verify_references(asset_root, event)
        classification = 'authorized-change'
    return {'state': deepcopy(following), 'classification': classification}
