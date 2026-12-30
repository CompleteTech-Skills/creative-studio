"""Bounded one-to-one evaluation of visible, labeled decomposition instances.

Inputs are annotations supplied by the caller. This module measures overlap;
it does not establish semantic correctness or approve an annotation.
"""
from asset_contracts import MAX_SOURCE_PIXELS
from decomposition_masks import MAX_COMPONENTS
from decomposition_quality import _binary_mask, binary_mask_metrics, semantic_label_metrics
from PIL import Image


UNKNOWN_LABELS = frozenset({'unknown', 'uncertain'})
DEFAULT_MAX_PIXELS = 64_000_000
DEFAULT_MAX_ASSIGNMENT_WORK = 2_000_000


def _canvas(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(n) is not int or n <= 0 for n in value)):
        raise ValueError('canvas_size must contain two positive integers')
    width, height = value
    if width * height > MAX_SOURCE_PIXELS:
        raise ValueError('evaluation canvas exceeds canonical source pixel bound')
    return width, height


def _evaluation(value, name, size):
    if not isinstance(value, dict):
        raise ValueError(name + ' must be a mapping')
    source = value.get('source_identity')
    if not isinstance(source, str) or not source.strip() or len(source) > 256:
        raise ValueError(name + ' source_identity must be nonempty bounded text')
    if _canvas(value.get('canvas_size')) != size:
        raise ValueError(name + ' canvas dimensions differ')
    parts = value.get('parts')
    if not isinstance(parts, list) or len(parts) > MAX_COMPONENTS:
        raise ValueError(name + ' parts must be a bounded list')
    normalized = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError(name + ' parts must be mappings')
        label, mask = part.get('label'), part.get('mask')
        if not isinstance(label, str) or not label.strip() or len(label) > 256:
            raise ValueError('instance labels must be nonempty bounded strings')
        if not isinstance(mask, Image.Image) or mask.mode != 'L':
            raise ValueError('evaluation masks must be source-space grayscale images')
        if mask.size != size:
            raise ValueError('instance mask dimensions differ from source canvas')
        normalized.append({'label': label, 'mask': mask})
    return source, normalized


def _assignment(weights):
    """Maximum-weight square assignment, via the O(n^3) Hungarian method."""
    n = len(weights)
    if n == 0:
        return []
    # Hungarian shortest augmenting path formulation. Rows and columns are
    # visited in canonical order; strict comparisons preserve deterministic ties.
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float('inf')] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float('inf')
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cost = -weights[i0 - 1][j - 1] - u[i0] - v[j]
                    if cost < minv[j]:
                        minv[j], way[j] = cost, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    result = [-1] * n
    for j in range(1, n + 1):
        if p[j]:
            result[p[j] - 1] = j - 1
    return result


def instance_metrics(reference, proposal, threshold=0.5,
                     max_pixels=DEFAULT_MAX_PIXELS,
                     max_assignment_work=DEFAULT_MAX_ASSIGNMENT_WORK):
    """Compare reviewed and proposed visible instances on one source canvas.

    Each evaluation mapping contains ``source_identity``, ``canvas_size`` and
    ``parts``; each part is ``{'label': str, 'mask': PIL-L}``. Labels match
    exactly. ``unknown``, ``uncertain`` and ``mystery`` (case-insensitive after trimming)
    are excluded from scored categories and counted separately.
    """
    if (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
        raise ValueError('IoU threshold must be between 0 and 1')
    if type(max_pixels) is not int or max_pixels <= 0:
        raise ValueError('max_pixels must be a positive integer')
    if type(max_assignment_work) is not int or max_assignment_work <= 0:
        raise ValueError('max_assignment_work must be a positive integer')
    if not isinstance(reference, dict):
        raise ValueError('reference must be a mapping')
    size = _canvas(reference.get('canvas_size'))
    ref_source, refs = _evaluation(reference, 'reference', size)
    pred_source, preds = _evaluation(proposal, 'proposal', size)
    if ref_source != pred_source:
        raise ValueError('source identities differ')
    all_refs, all_preds = refs, preds
    validated_mask_count = len(all_refs) + len(all_preds)
    unknown_ref = [p for p in refs if p['label'].strip().lower() in UNKNOWN_LABELS]
    unknown_pred = [p for p in preds if p['label'].strip().lower() in UNKNOWN_LABELS]
    refs = [p for p in refs if p['label'].strip().lower() not in UNKNOWN_LABELS]
    preds = [p for p in preds if p['label'].strip().lower() not in UNKNOWN_LABELS]
    labels = sorted({p['label'] for p in refs} | {p['label'] for p in preds})

    # Include validation of each supplied mask and every candidate pair's mask
    # comparison. Check before binary_mask_metrics scans candidate pairs.
    comparisons = sum(sum(p['label'] == label for p in refs)
                      * sum(p['label'] == label for p in preds) for label in labels)
    pixel_work = size[0] * size[1] * (validated_mask_count + comparisons)
    if pixel_work > min(max_pixels, MAX_SOURCE_PIXELS * 2):
        raise ValueError('instance mask pixel work exceeds declared bound')

    for part in all_refs + all_preds:
        _binary_mask(part['mask'])
        part['_bytes'] = part['mask'].tobytes()
    # Canonical ordering makes tie resolution and result records independent of
    # the caller's list order. Identical masks are interchangeable instances.
    refs.sort(key=lambda item: (item['label'], item['_bytes']))
    preds.sort(key=lambda item: (item['label'], item['_bytes']))

    label_count_metrics = semantic_label_metrics(
        [part['label'] for part in refs], [part['label'] for part in preds])

    categories = {}
    all_matches = []
    total_ref = total_pred = matched_count = 0
    total_work = 0
    for label in labels:
        left = [p for p in refs if p['label'] == label]
        right = [p for p in preds if p['label'] == label]
        n, m = len(left), len(right)
        # Pad with dummy rows/columns so unmatched instances are legal. The
        # Hungarian matrix dimension is at most 2*MAX_COMPONENTS; account for
        # its cubic work before constructing or solving it.
        dimension = n + m
        total_work += dimension ** 3
        if total_work > max_assignment_work:
            raise ValueError('assignment work exceeds declared bound')
        pair_metrics = {}
        weights = [[0.0] * dimension for _ in range(dimension)]
        for i, ref_part in enumerate(left):
            for j, pred_part in enumerate(right):
                metric = binary_mask_metrics(ref_part['mask'], pred_part['mask'])
                pair_metrics[i, j] = metric
                iou = metric['iou']
                if iou is not None and iou >= threshold:
                    weights[i][j] = iou
        assignment = _assignment(weights)
        selected = []
        for i in range(n):
            j = assignment[i]
            metric = pair_metrics.get((i, j))
            if j < m and metric is not None and metric['iou'] is not None and metric['iou'] >= threshold:
                selected.append({'label': label, 'reference_index': i,
                                 'proposal_index': j, 'iou': metric['iou']})
        tp, fn, fp = len(selected), n - len(selected), m - len(selected)
        total_ref += n
        total_pred += m
        matched_count += tp
        all_matches.extend(selected)
        categories[label] = {
            'reference_instances': n, 'proposal_instances': m,
            'matched_instances': tp, 'misses': fn, 'extra_predictions': fp,
            'matched_ious': [item['iou'] for item in selected],
            'precision': tp / m if m else None,
            'recall': tp / n if n else None,
        }
    all_matches.sort(key=lambda item: (item['label'], item['reference_index'], item['proposal_index']))
    return {
        'reference_instances': total_ref,
        'proposal_instances': total_pred,
        'matched_instances': matched_count,
        'misses': {label: data['misses'] for label, data in categories.items() if data['misses']},
        'extra_predictions': {label: data['extra_predictions'] for label, data in categories.items()
                              if data['extra_predictions']},
        'matched_ious': [item['iou'] for item in all_matches],
        'matches': all_matches,
        'categories': categories,
        'label_count_metrics': label_count_metrics,
        'unknown_reference_instances': len(unknown_ref),
        'unknown_proposal_instances': len(unknown_pred),
        'semantic_approval': False,
    }
