"""Bounded planar checks for flat packaging panels and named sheet segments.

Coordinates are finite (x, y) pairs in one common sheet unit. This module is
deliberately independent of fabrication policy and fold evaluation.
"""

import math
from collections.abc import Mapping

MAX_PANELS = 512
MAX_VERTICES_PER_PANEL = 4096
MAX_SEGMENTS = 4096
MAX_CANDIDATE_PAIRS = 100_000


def _point(value):
    try:
        x, y = value
        point = (float(x), float(y))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('points must contain two finite numbers') from exc
    if not all(math.isfinite(v) for v in point):
        raise ValueError('points must contain two finite numbers')
    return point


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _epsilon(*points):
    extent = max((max(p[0] for p in points) - min(p[0] for p in points)),
                 (max(p[1] for p in points) - min(p[1] for p in points)), 1.0)
    return 1e-12 * extent * extent


def _on_segment(p, a, b, eps):
    return (abs(_cross(a, b, p)) <= eps
            and min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)


def _segment_relation(a, b, c, d):
    """Return ``cross``, ``overlap``, ``touch`` or ``none`` for two segments."""
    eps = _epsilon(a, b, c, d)
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    if ((ab_c > eps and ab_d < -eps or ab_c < -eps and ab_d > eps)
            and (cd_a > eps and cd_b < -eps or cd_a < -eps and cd_b > eps)):
        return 'cross'
    if (abs(ab_c) <= eps and abs(ab_d) <= eps
            and abs(cd_a) <= eps and abs(cd_b) <= eps):
        axis = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1
        low = max(min(a[axis], b[axis]), min(c[axis], d[axis]))
        high = min(max(a[axis], b[axis]), max(c[axis], d[axis]))
        length_eps = 1e-12 * max(abs(a[axis]), abs(b[axis]), abs(c[axis]), abs(d[axis]), 1.0)
        if high - low > length_eps:
            return 'overlap'
        if high >= low - length_eps:
            return 'touch'
        return 'none'
    if (abs(ab_c) <= eps and _on_segment(c, a, b, eps)
            or abs(ab_d) <= eps and _on_segment(d, a, b, eps)
            or abs(cd_a) <= eps and _on_segment(a, c, d, eps)
            or abs(cd_b) <= eps and _on_segment(b, c, d, eps)):
        return 'touch'
    return 'none'


def _inside(point, polygon, charge):
    """Strict point-in-polygon test; boundary points are not inside."""
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        charge()
        eps = _epsilon(point, a, b)
        if _on_segment(point, a, b, eps):
            return False
        if (a[1] > point[1]) != (b[1] > point[1]):
            x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > point[0]:
                inside = not inside
    return inside


def _bounds(points):
    return (min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points))


def _boxes_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _diagnostic(code, panel_ids=(), segment_ids=()):
    return {'code': code, 'panel_ids': tuple(sorted(panel_ids)),
            'segment_ids': tuple(sorted(segment_ids))}


def validate_layout(panels, cuts=(), creases=(), *, max_candidate_pairs=MAX_CANDIDATE_PAIRS):
    """Return stable diagnostics for panel and cut/crease geometry.

    Candidate work is charged before each panel, edge, or named-segment pair
    and each point-in-polygon edge check. Exceeding the caller's positive
    budget raises ``ValueError``.
    Panels map IDs to polygon vertices; cuts and creases map IDs to two points.
    """
    if type(max_candidate_pairs) is not int or not 1 <= max_candidate_pairs <= MAX_CANDIDATE_PAIRS:
        raise ValueError('invalid candidate-pair budget')
    if cuts == ():
        cuts = {}
    if creases == ():
        creases = {}
    if not all(isinstance(value, Mapping) for value in (panels, cuts, creases)):
        raise ValueError('panels, cuts, and creases must be mappings')
    if len(panels) > MAX_PANELS or len(cuts) + len(creases) > MAX_SEGMENTS:
        raise ValueError('geometry input limit exceeded')

    normalized_panels = {}
    for name, values in panels.items():
        if not isinstance(name, str) or not name:
            raise ValueError('panel IDs must be nonempty strings')
        try:
            points = tuple(_point(p) for p in values)
        except TypeError as exc:
            raise ValueError('panel vertices must be a sequence') from exc
        if not 3 <= len(points) <= MAX_VERTICES_PER_PANEL:
            raise ValueError('panels require 3..4096 vertices')
        normalized_panels[name] = points

    normalized_segments = {}
    segment_kinds = {}
    for kind, source in (('cut', cuts), ('crease', creases)):
        for name, value in source.items():
            if not isinstance(name, str) or not name or name in normalized_segments:
                raise ValueError('segment IDs must be unique nonempty strings')
            try:
                start, end = value
                normalized_segments[name] = (_point(start), _point(end))
            except (TypeError, ValueError) as exc:
                raise ValueError('segments require two finite endpoints') from exc
            segment_kinds[name] = kind

    diagnostics = []
    budget = 0

    def charge():
        nonlocal budget
        budget += 1
        if budget > max_candidate_pairs:
            raise ValueError('candidate-pair budget exceeded')

    panel_names = sorted(normalized_panels)
    for name in panel_names:
        polygon = normalized_panels[name]
        n = len(polygon)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or i == 0 and j == n - 1:
                    continue
                charge()
                if _segment_relation(polygon[i], polygon[(i + 1) % n],
                                     polygon[j], polygon[(j + 1) % n]) != 'none':
                    diagnostics.append(_diagnostic('PANEL_SELF_INTERSECTION', (name,)))
                    break
            else:
                continue
            break

    for index, left_name in enumerate(panel_names):
        left = normalized_panels[left_name]
        left_box = _bounds(left)
        for right_name in panel_names[index + 1:]:
            right = normalized_panels[right_name]
            if not _boxes_overlap(left_box, _bounds(right)):
                continue
            charge()
            proper_crossing = False
            left_edges = list(zip(left, left[1:] + left[:1]))
            right_edges = list(zip(right, right[1:] + right[:1]))
            left_splits = [[a, b] for a, b in left_edges]
            right_splits = [[a, b] for a, b in right_edges]
            same_side_overlap = False
            def signed_area(polygon):
                origin = polygon[0]
                return sum(_cross(origin, a, b) for a, b in
                           zip(polygon[1:-1], polygon[2:]))

            left_area, right_area = signed_area(left), signed_area(right)
            for i, (a, b) in enumerate(left_edges):
                for j, (c, d) in enumerate(right_edges):
                    charge()
                    relation = _segment_relation(a, b, c, d)
                    proper_crossing |= relation == 'cross'
                    if relation in ('touch', 'overlap'):
                        eps = _epsilon(a, b, c, d)
                        left_splits[i].extend(p for p in (c, d) if _on_segment(p, a, b, eps))
                        right_splits[j].extend(p for p in (a, b) if _on_segment(p, c, d, eps))
                    if relation == 'overlap':
                        # Polygon winding determines which side of each directed
                        # edge is interior, even when an outline is subdivided.
                        dot = (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1])
                        same_side_overlap |= left_area * right_area * dot > 0
            left_inside = any(_inside(point, right, charge) for point in left)
            right_inside = any(_inside(point, left, charge) for point in right)
            coincident = len(left) == len(right) and set(left) == set(right)
            def piece_inside(edges, splits, polygon):
                for (a, b), points in zip(edges, splits):
                    axis = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1
                    points = sorted(set(points), key=lambda p: p[axis])
                    for start, end in zip(points, points[1:]):
                        midpoint = (start[0] / 2 + end[0] / 2, start[1] / 2 + end[1] / 2)
                        if _inside(midpoint, polygon, charge):
                            return True
                return False

            if proper_crossing or coincident:
                diagnostics.append(_diagnostic('PANEL_INTERSECTION', (left_name, right_name)))
            elif left_inside or right_inside:
                diagnostics.append(_diagnostic('PANEL_CONTAINMENT', (left_name, right_name)))
            elif (same_side_overlap or piece_inside(left_edges, left_splits, right)
                  or piece_inside(right_edges, right_splits, left)):
                diagnostics.append(_diagnostic('PANEL_INTERSECTION', (left_name, right_name)))

    segment_names = sorted(normalized_segments)
    for name in segment_names:
        if segment_kinds[name] == 'cut' and normalized_segments[name][0] == normalized_segments[name][1]:
            diagnostics.append(_diagnostic('SEGMENT_ZERO_LENGTH', segment_ids=(name,)))

    for index, left_name in enumerate(segment_names):
        a, b = normalized_segments[left_name]
        if a == b:
            continue
        for right_name in segment_names[index + 1:]:
            c, d = normalized_segments[right_name]
            if c == d or not _boxes_overlap(_bounds((a, b)), _bounds((c, d))):
                continue
            charge()
            relation = _segment_relation(a, b, c, d)
            left_kind, right_kind = segment_kinds[left_name], segment_kinds[right_name]
            ids = (left_name, right_name)
            same_cut = left_kind == right_kind == 'cut'
            same_crease = left_kind == right_kind == 'crease'
            if same_cut and {a, b} == {c, d}:
                diagnostics.append(_diagnostic('SEGMENT_DUPLICATE', segment_ids=ids))
            elif relation == 'overlap' and not same_crease:
                diagnostics.append(_diagnostic('SEGMENT_OVERLAP', segment_ids=ids))
            elif relation == 'cross':
                diagnostics.append(_diagnostic('SEGMENT_INTERSECTION', segment_ids=ids))

    return sorted(diagnostics, key=lambda item: (item['code'], item['panel_ids'], item['segment_ids']))
