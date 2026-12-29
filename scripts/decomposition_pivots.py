"""Read-only source-mask attachment evidence; suggestions require human review.

This standalone helper does not update a manifest or establish a rig. Coordinates
are integer source pixel locations, and the returned point is always on the child
mask. Contact means overlap or 8-neighbor adjacency, never a bridged gap.
"""
from __future__ import annotations

from collections import deque
from PIL import Image, ImageChops, ImageFilter

from asset_contracts import MAX_SOURCE_PIXELS

MAX_PIVOT_PIXELS = MAX_SOURCE_PIXELS


def suggest_pivot(parent, child, parent_mask, child_mask):
    """Suggest a child pivot from one connected contact, or report uncertainty.

    Components are recognized records with id, category, parent_id and pivot;
    masks are same-size source-canvas PIL binary 1/L images. Existing child
    pivots are returned unchanged as existing, never treated as a suggestion.
    Evidence is geometric only and cannot identify a hidden anatomical joint.
    """
    if not isinstance(parent, dict) or not isinstance(child, dict):
        raise ValueError('parent and child must be component records')
    for record in (parent, child):
        if (not isinstance(record.get('id'), str) or not record['id'] or
                not isinstance(record.get('category'), str) or
                record['category'].strip().lower() in ('', 'unknown', 'unassigned')):
            raise ValueError('components must have recognized ids and categories')
    if parent['id'] == child['id'] or child.get('parent_id') != parent['id']:
        raise ValueError('child must name the supplied distinct parent')
    for mask in (parent_mask, child_mask):
        if not isinstance(mask, Image.Image) or mask.mode not in ('1', 'L'):
            raise ValueError('masks must be single-channel binary images')
        if mask.width < 1 or mask.height < 1 or mask.width * mask.height > MAX_PIVOT_PIXELS:
            raise ValueError('mask pixel bound exceeded')
    if parent_mask.size != child_mask.size:
        raise ValueError('masks must share the source canvas size')
    masks = [m.convert('L') for m in (parent_mask, child_mask)]
    for mask in masks:
        if any(mask.histogram()[1:255]):
            raise ValueError('masks must be binary 0/255')
    if child.get('pivot') is not None:
        return {'status': 'existing', 'point': list(child['pivot']), 'confidence': None,
                'evidence': {'kind': 'manual', 'note': 'Existing pivot retained; no suggestion made.'}}

    parent_l, child_l = masks
    overlap = ImageChops.multiply(parent_l, child_l)
    contact = ImageChops.multiply(parent_l.filter(ImageFilter.MaxFilter(3)), child_l)
    width, height = contact.size
    pending = bytearray(contact.tobytes())
    regions = 0
    for start in range(len(pending)):
        if not pending[start]:
            continue
        regions += 1
        pending[start] = 0
        queue = deque([start])
        while queue:
            index = queue.popleft()
            x, y = index % width, index // width
            for ny in range(max(0, y - 1), min(height, y + 2)):
                for nx in range(max(0, x - 1), min(width, x + 2)):
                    neighbor = ny * width + nx
                    if pending[neighbor]:
                        pending[neighbor] = 0
                        queue.append(neighbor)
    if regions > 1:
        return {'status': 'uncertain', 'point': None, 'confidence': 0.0,
                'evidence': {'kind': 'disconnected', 'regions': regions,
                             'note': 'Multiple disconnected contact regions; inspect manually.'}}
    if not regions:
        return {'status': 'uncertain', 'point': None, 'confidence': 0.0,
                'evidence': {'kind': 'missing', 'regions': 0,
                             'note': 'No overlap or adjacent pixels; inspect the gap manually.'}}
    # Prefer overlap pixels as the strongest direct evidence when present.
    kind = 'overlap' if overlap.getbbox() else 'contact'
    data = (overlap if kind == 'overlap' else contact).tobytes()
    count = sx = sy = 0
    for index, value in enumerate(data):
        if value:
            count += 1
            sx += index % width
            sy += index // width
    # Integer arithmetic gives a deterministic observed pixel nearest the centroid.
    point = min((i for i, value in enumerate(data) if value),
                key=lambda i: ((i % width * count - sx) ** 2 + (i // width * count - sy) ** 2, i))
    return {'status': 'suggested', 'point': [point % width, point // width], 'confidence': 0.3,
            'evidence': {'kind': kind, 'regions': 1, 'pixels': count,
                         'note': 'Observed child pixels near the contact centroid; review anatomy and hidden geometry.'}}
