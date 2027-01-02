"""Bounded evidence about proposed masks and effective source-pixel ownership.

This is a diagnostic view of the existing extraction rule. It does not alter
candidate masks, infer hidden pixels, or apply source alpha to membership.
"""
from __future__ import annotations

from PIL import Image, ImageChops

from decomposition_masks import (MAX_COMPONENTS, MAX_MASK_PIXELS, binary, count,
                                 intersect, subtract, union)
from extract_strip_frames import connected_components


def _regions(mask):
    """Return deterministic source-coordinate boxes for 8-connected islands."""
    rgba = Image.new('RGBA', mask.size)
    rgba.putalpha(binary(mask))
    return sorted((list(component['bbox']) for component in connected_components(rgba)),
                  key=lambda box: (box[1], box[0], box[3], box[2]))


def _validate_mask(mask, size, label):
    if not isinstance(mask, Image.Image) or mask.size != size or mask.mode not in ('1', 'L'):
        raise ValueError(label + ' must be a full-canvas single-channel mask')
    if mask.mode == 'L' and any(mask.histogram()[1:255]):
        raise ValueError(label + ' must use binary 0/255 membership')
    return binary(mask)


def analyze_conflicts(source, foreground_mask, candidates):
    """Compare original binary candidate masks with frontmost effective ownership.

    Candidate priority is the extractor's descending ``(z_index, id)`` rule;
    thus equal-priority IDs are resolved in descending lexical order. Pair
    counts describe each pair intersection and can overlap in a three-way
    conflict. ``contested_pixels`` counts the union once.
    """
    if not isinstance(source, Image.Image) or source.mode not in ('RGBA', 'RGB'):
        raise ValueError('source must be an RGB or RGBA image')
    size = source.size
    if size[0] * size[1] > MAX_MASK_PIXELS:
        raise ValueError('conflict analysis exceeds source mask resource bound')
    foreground = _validate_mask(foreground_mask, size, 'foreground mask')
    if not isinstance(candidates, list) or len(candidates) > MAX_COMPONENTS:
        raise ValueError('candidates must be a bounded list')
    ids = set()
    normalized = []
    for item in candidates:
        if not isinstance(item, dict) or set(item) != {'id', 'z_index', 'mask'}:
            raise ValueError('each candidate requires id, z_index, and mask')
        identifier, z_index = item['id'], item['z_index']
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError('candidate IDs must be unique nonempty text')
        if type(z_index) is not int:
            raise ValueError('candidate z_index must be an integer')
        ids.add(identifier)
        mask = _validate_mask(item['mask'], size, 'candidate mask')
        normalized.append({'id': identifier, 'z_index': z_index, 'mask': mask})

    pair_records = []
    contested = Image.new('L', size)
    proposed = {item['id']: item['mask'] for item in normalized}
    effective = {item['id']: Image.new('L', size) for item in normalized}
    occupied = Image.new('L', size)
    in_foreground = {identifier: intersect(mask, foreground)
                     for identifier, mask in proposed.items()}
    for index, first in enumerate(normalized):
        for second in normalized[index + 1:]:
            shared = intersect(in_foreground[first['id']], in_foreground[second['id']])
            if count(shared):
                contested = union(contested, shared)
                pair_records.append({'ids': sorted([first['id'], second['id']]),
                                     'contested_pixels': count(shared),
                                     'regions': _regions(shared)})
    for item in sorted(normalized, key=lambda value: (value['z_index'], value['id']), reverse=True):
        visible = subtract(in_foreground[item['id']], occupied)
        effective[item['id']] = visible
        occupied = union(occupied, visible)
    unassigned = subtract(foreground, occupied)
    alpha = source.convert('RGBA').getchannel('A')
    fractional = Image.frombytes('L', size,
        bytes(255 if 0 < value < 255 else 0 for value in alpha.tobytes()))
    candidate_records = []
    for item in normalized:
        identifier = item['id']
        fractional_owned = intersect(item['mask'], fractional)
        candidate_records.append({
            'id': identifier, 'z_index': item['z_index'],
            'proposed_pixels': count(item['mask']),
            'foreground_clipped_pixels': count(subtract(item['mask'], foreground)),
            'effective_pixels': count(effective[identifier]),
            'fully_displaced': count(effective[identifier]) == 0,
            'source_alpha_fractional_pixels': count(fractional_owned),
        })
    return {
        'evidence': 'ownership-evidence',
        'ownership_rule': 'frontmost-z-then-id',
        'candidates': candidate_records,
        'pairs': pair_records,
        'contested_pixels': count(contested),
        'regions': _regions(contested),
        'unassigned_pixels': count(unassigned),
        'unassigned_mask': unassigned,
    }
