"""Detached, source-backed suggestions for semantic component hierarchies.

The module proposes editable metadata only. It does not modify annotations,
masks, source pixels, review records, or approval state.
"""
from __future__ import annotations

import copy
import hashlib
import re

from PIL import Image

from decomposition_pivots import MAX_PIVOT_PIXELS, suggest_pivot
from decomposition_spec import validate_relations

DEFAULT_MAX_PAIRS = 4096
DEFAULT_MAX_PIXELS = MAX_PIVOT_PIXELS


def _tokens(record):
    text = ' '.join(str(record.get(key, '')) for key in ('id', 'name', 'category')).lower()
    return set(value for value in re.split(r'[^a-z0-9-]+', text) if value)


def _semantic_score(parent, child):
    """Return a conservative semantic compatibility score, or zero if unknown."""
    p, c = _tokens(parent), _tokens(child)
    # Explicitly useful relations across common creature and mechanical labels.
    if c & {'eye', 'eyelid', 'eyebrow', 'mouth', 'nose', 'nostril', 'ear', 'face'}:
        return 12 if p & {'head', 'face', 'skull'} else 0
    if c & {'finger', 'gripper', 'claw', 'hand'}:
        return 10 if p & {'arm', 'forearm', 'wrist', 'hand'} else 0
    if c & {'forearm', 'lowerarm', 'lower-arm'}:
        return 11 if p & {'upperarm', 'upper-arm', 'arm', 'shoulder'} else 0
    if c & {'upperarm', 'upper-arm', 'arm', 'wing', 'tail', 'leg', 'neck'}:
        return 8 if p & {'body', 'torso', 'chassis', 'trunk'} else 0
    if c & {'head', 'skull'}:
        return 8 if p & {'body', 'torso', 'chassis', 'trunk', 'neck'} else 0
    if c & {'foot', 'paw', 'hoof'}:
        return 9 if p & {'leg', 'lowerleg', 'lower-leg', 'ankle'} else 0
    # Segment chain and neutral attachment labels are deliberately weaker.
    if c & {'arm', 'segment', 'link'} and p & {'arm', 'upperarm', 'upper-arm', 'chassis', 'body'}:
        return 4
    return 0


def _validate_mask(identifier, mask, size=None):
    if not isinstance(mask, Image.Image) or mask.mode not in ('1', 'L'):
        raise ValueError('mask for ' + identifier + ' must be a single-channel binary image')
    if mask.width < 1 or mask.height < 1 or mask.width * mask.height > MAX_PIVOT_PIXELS:
        raise ValueError('mask pixel bound exceeded')
    if size is not None and mask.size != size:
        raise ValueError('component masks must share one source canvas size')
    if any(mask.convert('L').histogram()[1:255]):
        raise ValueError('masks must be binary 0/255')


def _mask_digest(masks):
    digest = hashlib.sha256()
    for identifier in sorted(masks):
        mask = masks[identifier].convert('L')
        digest.update(identifier.encode('utf-8') + b'\0')
        digest.update(f'{mask.width}x{mask.height}\0'.encode('ascii'))
        digest.update(mask.tobytes())
    return digest.hexdigest()


def _would_cycle(parent_id, child_id, parents):
    current = parent_id
    seen = set()
    while current is not None and current not in seen:
        if current == child_id:
            return True
        seen.add(current)
        current = parents.get(current)
    return current is not None


def suggest_hierarchies(components, masks, source_sha256, annotation_sha256,
                        max_pairs=DEFAULT_MAX_PAIRS, max_pixels=DEFAULT_MAX_PIXELS):
    """Return a detached review proposal for recognized components and masks.

    Semantic compatibility is necessary but not sufficient: a parent proposal
    also needs observed overlap or 8-neighbor contact. Similar competing parents,
    missing contact, and unknown semantic relationships stay unresolved.
    """
    if not isinstance(components, list) or not components:
        raise ValueError('components must be a nonempty list')
    for name, value in (('source_sha256', source_sha256), ('annotation_sha256', annotation_sha256)):
        if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
            raise ValueError(name + ' must be a lowercase SHA-256 digest')
    if (not isinstance(max_pairs, int) or isinstance(max_pairs, bool) or max_pairs < 1 or
            not isinstance(max_pixels, int) or isinstance(max_pixels, bool) or max_pixels < 1):
        raise ValueError('work bounds must be positive integers')
    if any(not isinstance(record, dict) or not isinstance(record.get('id'), str) or
           not isinstance(record.get('category'), str) or
           record['category'].strip().lower() in ('', 'unknown', 'unassigned') for record in components):
        raise ValueError('components must have ids and recognized categories')
    ids = [record['id'] for record in components]
    if len(ids) != len(set(ids)):
        raise ValueError('component ids must be unique')
    if not isinstance(masks, dict) or set(masks) != set(ids):
        raise ValueError('masks must map every component id exactly once')
    size = None
    for identifier in ids:
        _validate_mask(identifier, masks[identifier], size)
        size = masks[identifier].size if size is None else size
    pair_count = len(ids) * (len(ids) - 1)
    if pair_count > max_pairs:
        raise ValueError('component pair work bound exceeded')
    if pair_count * size[0] * size[1] > max_pixels:
        raise ValueError('component pixel work bound exceeded')

    records = copy.deepcopy(components)
    by_id = {record['id']: record for record in records}
    parents = {record['id']: record.get('parent_id') for record in records}
    rows = {record['id']: {**copy.deepcopy(record), 'proposed_parent_id': record.get('parent_id'),
                           'proposed_pivot': copy.deepcopy(record.get('pivot')),
                           'observations': [], 'uncertainty': []} for record in records}

    # Existing manual hierarchy and pivot data are authoritative.
    candidate_lists = {}
    for child in records:
        child_id = child['id']
        if child.get('parent_id') is not None:
            parent_id = child['parent_id']
            rows[child_id]['observations'].append({'kind': 'manual-parent', 'parent_id': parent_id})
            parent = by_id.get(parent_id)
            if parent is not None and child.get('pivot') is None:
                child_copy = copy.deepcopy(child)
                pivot = suggest_pivot(copy.deepcopy(parent), child_copy,
                                      masks[parent_id].copy(), masks[child_id].copy())
                rows[child_id]['observations'].append({'kind': 'manual-parent-contact',
                                                       'parent_id': parent_id,
                                                       'status': pivot['status'],
                                                       'evidence': copy.deepcopy(pivot['evidence'])})
                if pivot['status'] == 'suggested':
                    rows[child_id]['proposed_pivot'] = copy.deepcopy(pivot['point'])
                    rows[child_id]['observations'].append({'kind': 'pivot-contact',
                                                           'point': copy.deepcopy(pivot['point']),
                                                           'confidence': pivot['confidence']})
                elif pivot['status'] == 'uncertain':
                    rows[child_id]['uncertainty'].append('Manual parent retained; pivot contact is uncertain.')
            continue
        if child.get('pivot') is not None:
            rows[child_id]['observations'].append({'kind': 'manual-pivot', 'point': copy.deepcopy(child['pivot'])})
        candidates = []
        unsupported = []
        for parent in records:
            if parent['id'] == child_id:
                continue
            semantic = _semantic_score(parent, child)
            if semantic <= 0:
                continue
            # Detached records make suggest_pivot's candidate-parent contract explicit.
            parent_copy, child_copy = copy.deepcopy(parent), copy.deepcopy(child)
            child_copy['parent_id'] = parent_copy['id']
            child_copy['pivot'] = None  # Measure contact independently of any manual pivot.
            pivot = suggest_pivot(parent_copy, child_copy, masks[parent['id']].copy(), masks[child_id].copy())
            if pivot['status'] == 'suggested':
                evidence = copy.deepcopy(pivot['evidence'])
                contact_strength = 2 if evidence['kind'] == 'overlap' else 1
                candidates.append((semantic * 10 + contact_strength, parent['id'], pivot, semantic))
            else:
                unsupported.append({'kind': 'candidate-without-contact', 'parent_id': parent['id'],
                                    'semantic_score': semantic,
                                    'evidence': copy.deepcopy(pivot['evidence'])})
        candidates.sort(key=lambda item: (-item[0], item[1]))
        candidate_lists[child_id] = (candidates, unsupported)

    # Apply only a clear best match and keep the resulting graph acyclic.
    for child in records:
        child_id = child['id']
        if child.get('parent_id') is not None:
            continue
        candidates, unsupported = candidate_lists.get(child_id, ([], []))
        if not candidates:
            rows[child_id]['uncertainty'].append('No semantically compatible parent has observed mask contact.')
            rows[child_id]['observations'].extend(unsupported)
            continue
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] <= 1:
            rows[child_id]['uncertainty'].append('Competing parents have similarly strong semantic and contact evidence.')
            rows[child_id]['observations'].extend(
                {'kind': 'candidate-contact', 'parent_id': item[1], 'evidence': item[2]['evidence']}
                for item in candidates)
            continue
        _, parent_id, pivot, semantic = candidates[0]
        if _would_cycle(parent_id, child_id, parents):
            rows[child_id]['uncertainty'].append('The strongest parent candidate would create a hierarchy cycle.')
            rows[child_id]['observations'].append({'kind': 'candidate-contact', 'parent_id': parent_id,
                                                   'evidence': copy.deepcopy(pivot['evidence'])})
            continue
        parents[child_id] = parent_id
        rows[child_id]['proposed_parent_id'] = parent_id
        rows[child_id]['observations'].append({'kind': 'semantic-contact', 'parent_id': parent_id,
                                               'semantic_score': semantic,
                                               'evidence': copy.deepcopy(pivot['evidence'])})
        if child.get('pivot') is None and pivot['point'] is not None:
            rows[child_id]['proposed_pivot'] = copy.deepcopy(pivot['point'])
            rows[child_id]['observations'].append({'kind': 'pivot-contact', 'point': copy.deepcopy(pivot['point']),
                                                   'confidence': pivot['confidence']})
        elif pivot['status'] == 'uncertain':
            rows[child_id]['uncertainty'].append('Parent relation lacks a single connected contact location.')

    # The same strict relation validator used by decomposition manifests checks the proposal.
    validated = copy.deepcopy(records)
    for record in validated:
        record['parent_id'] = parents[record['id']]
        record.setdefault('pivot', None)
        record.setdefault('attachments', [])
        record.setdefault('occlusion', {'occluded_by': []})
    tree_valid = True
    try:
        validate_relations(validated, size)
    except (ValueError, KeyError, TypeError):
        tree_valid = False
    if not tree_valid:
        raise ValueError('proposed hierarchy failed decomposition relation validation')
    return {'schema_version': 1, 'source_sha256': source_sha256,
            'annotation_sha256': annotation_sha256, 'mask_sha256': _mask_digest(masks),
            'tree_valid': tree_valid, 'components': [rows[identifier] for identifier in ids]}
