"""Read-only final-difference metrics for paired visible decomposition parts.

Identities are supplied by the caller; this module does not infer ownership,
record review actions, measure elapsed time, or approve a result.
"""
from asset_contracts import MAX_SOURCE_PIXELS
from decomposition_masks import MAX_COMPONENTS
from decomposition_quality import binary_mask_metrics, _binary_mask


def correction_metrics(original, reviewed, canvas_size):
    """Compare lists of {component_id, label, mask} on one source canvas.

    Masks are binary PIL L images in source coordinates. Stable component IDs
    pair parts regardless of label or order. Pixel totals cover matched parts
    only, summed per part (overlapping pixels can therefore be counted twice).
    Added and removed parts are counted separately, not as pixel changes.
    Final differences cannot recover individual edits or time spent.
    """
    if (not isinstance(canvas_size, (tuple, list)) or len(canvas_size) != 2
            or any(type(n) is not int or n <= 0 for n in canvas_size)
            or canvas_size[0] * canvas_size[1] > MAX_SOURCE_PIXELS):
        raise ValueError('canvas size must be positive and within the source pixel bound')
    size = tuple(canvas_size)

    def index(parts):
        if not isinstance(parts, list) or len(parts) > MAX_COMPONENTS:
            raise ValueError('parts must be a bounded list')
        result = {}
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError('each part must be a mapping')
            identity, label, mask = (part.get(key) for key in ('component_id', 'label', 'mask'))
            for value in (identity, label):
                if not isinstance(value, str) or not value.strip() or len(value) > 256:
                    raise ValueError('component identities and labels must be nonempty bounded strings')
            if identity in result:
                raise ValueError('duplicate component identity')
            _binary_mask(mask)
            if mask.size != size:
                raise ValueError('part mask dimensions differ from source canvas')
            result[identity] = part
        return result

    before, after = index(original), index(reviewed)
    common = sorted(before.keys() & after.keys())
    matched = {}
    changed_labels = changed_masks = missing = extra = 0
    for identity in common:
        old, new = before[identity], after[identity]
        metrics = binary_mask_metrics(old['mask'], new['mask'])
        label_changed = old['label'] != new['label']
        mask_changed = bool(metrics['missing_pixels'] or metrics['extra_pixels'])
        changed_labels += label_changed
        changed_masks += mask_changed
        missing += metrics['missing_pixels']
        extra += metrics['extra_pixels']
        matched[identity] = {**metrics, 'label_changed': label_changed, 'mask_changed': mask_changed}
    return {'added_parts': len(after.keys() - before.keys()),
            'removed_parts': len(before.keys() - after.keys()),
            'changed_labels': changed_labels, 'changed_masks': changed_masks,
            'missing_pixels': missing, 'extra_pixels': extra, 'matched': matched}
