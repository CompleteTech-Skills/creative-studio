"""Sample checked sewing-pattern boundaries for a future mesher, without triangulating."""
from __future__ import annotations

import math

from cloth_pattern_contracts import dart_edges, lengths_within_allowance, seam_edges

# Bounds both output vertices and stitch entries, before allocating either.
MAX_SAMPLES = 1_000_000


def sample_boundaries(pattern, *, max_samples=MAX_SAMPLES):
    """Sample an already validated sewing-pattern-spec; see the cloth pattern guide for the result.

    Indices are local to a panel, and all outlines of that panel share one vertex array.
    Call cloth_pattern_contracts.validate_contract before calling this function.
    """
    if type(max_samples) is not int or not 0 <= max_samples <= MAX_SAMPLES:
        raise ValueError('invalid sample limit')
    panels = {p['id']: p for p in pattern['panels']}
    outlines = {}
    counts = {}
    for p in pattern['panels']:
        name = p['id']
        rings = [('outer', None, p['contour_m'])]
        rings += [('cutout', x['id'], x['contour_m']) for x in p['cutouts']]
        rings += [('dart', x['id'], x['contour_m']) for x in p['darts']]
        outlines[name] = rings
        for ring, (_, _, points) in enumerate(rings):
            for i, point in enumerate(points):
                length = math.dist(point, points[(i + 1) % len(points)])
                counts[name, ring, i] = math.ceil(length / p['triangle_target_edge_m'])

    groups = []
    def add_group(kind, name, a, b, pairs, flipped, target):
        edges = []
        for ra, ia, rb, ib in pairs:
            points_a, points_b = outlines[a][ra][2], outlines[b][rb][2]
            la = math.dist(points_a[ia], points_a[(ia + 1) % len(points_a)])
            lb = math.dist(points_b[ib], points_b[(ib + 1) % len(points_b)])
            n = math.ceil(max(la, lb) / target)
            counts[a, ra, ia] = counts[b, rb, ib] = n
            edges.append((ra, ia, rb, ib, la, lb, n))
        groups.append((kind, name, a, b, flipped, edges))

    for seam in pattern['seam_pairs']:
        a, b = seam['panel_a'], seam['panel_b']
        pairs = [(0, ia, 0, ib) for ia, ib in seam_edges(seam, len(outlines[a][0][2]), len(outlines[b][0][2]))]
        add_group('seam', seam['id'], a, b, pairs, seam['flip_direction'],
                  min(panels[a]['triangle_target_edge_m'], panels[b]['triangle_target_edge_m']))
    for p in pattern['panels']:
        a = p['id']
        for i, dart in enumerate(p['darts'], 1 + len(p['cutouts'])):
            pairs = [(i, ia, i, ib) for ia, ib in dart_edges(dart)]
            add_group('dart', dart['id'], a, a, pairs, True, p['triangle_target_edge_m'])

    # Include group endpoints conservatively; duplicate corners may reduce the actual count.
    budget = sum(counts.values()) + sum(sum(e[-1] + 1 for e in g[-1]) for g in groups)
    if budget > max_samples:
        raise ValueError('boundary sample limit exceeded')

    result = {'panels': {}, 'stitches': []}
    edge_indices = {}
    for name, rings in outlines.items():
        panel_result = {'vertices': [], 'contours': []}
        result['panels'][name] = panel_result
        vertices = panel_result['vertices']
        for ring, (kind, ident, points) in enumerate(rings):
            contour = []
            for i, start in enumerate(points):
                end = points[(i + 1) % len(points)]
                n = counts[name, ring, i]
                indices = []
                for j in range(n):
                    indices.append(len(vertices))
                    vertices.append(tuple(start) if j == 0 else tuple(x + (y - x) * (j / n) for x, y in zip(start, end)))
                edge_indices[name, ring, i] = indices
                contour.extend(indices)
            for i in range(len(points)):
                edge_indices[name, ring, i].append(edge_indices[name, ring, (i + 1) % len(points)][0])
            panel_result['contours'].append({'kind': kind, 'id': ident, 'indices': contour})

    for kind, ident, a, b, flipped, edges in groups:
        group = {'kind': kind, 'id': ident, 'edges': [], 'pairs': []}
        for ra, ia, rb, ib, la, lb, n in edges:
            left = edge_indices[a, ra, ia][:]
            right = edge_indices[b, rb, ib][:]
            if flipped:
                right.reverse()
            difference = abs(la - lb)
            slack = difference if lengths_within_allowance((la, lb), 0) else 0.0
            group['edges'].append({'a': left, 'b': right, 'lengths_m': (la, lb),
                                   'ease_fraction': 0.0 if slack else difference / min(la, lb),
                                   'numerical_slack_m': slack})
            paired = [((a, x), (b, y), 0.0) for x, y in zip(left, right)]
            if group['pairs'] and group['pairs'][-1] == paired[0]:
                paired = paired[1:]
            group['pairs'].extend(paired)
        if len(group['pairs']) > 1 and group['pairs'][-1] == group['pairs'][0]:
            group['pairs'].pop()
        result['stitches'].append(group)
    return result
