"""Preview rectangular holding tabs on supplied cutter-center contours.

This module does not calculate offsets or produce machine instructions.
"""

import math


def _simple_contour(points):
    """Reject crossings, nonadjacent contacts and adjacent retracing."""
    edges = list(zip(points, points[1:]))

    def orientation(a, b, c):
        x1, y1 = b[0] - a[0], b[1] - a[1]
        x2, y2 = c[0] - a[0], c[1] - a[1]
        cross = x1 * y2 - y1 * x2
        tolerance = 8 * math.ulp(max(abs(x1 * y2), abs(y1 * x2)))
        return 0 if abs(cross) <= tolerance else (1 if cross > 0 else -1)

    def on_segment(a, b, p):
        return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and
                min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))

    for i, (a, b) in enumerate(edges):
        for j in range(i + 1, len(edges)):
            c, d = edges[j]
            adjacent = j == i + 1 or (i == 0 and j == len(edges) - 1)
            if adjacent:
                shared, first, second = (b, a, d) if j == i + 1 else (a, b, c)
                if orientation(first, shared, second) == 0 and (
                    on_segment(first, shared, second) or on_segment(shared, second, first)
                ):
                    return False
                continue
            o1, o2 = orientation(a, b, c), orientation(a, b, d)
            o3, o4 = orientation(c, d, a), orientation(c, d, b)
            if ((o1 * o2 < 0 and o3 * o4 < 0) or
                (o1 == 0 and on_segment(a, b, c)) or
                (o2 == 0 and on_segment(a, b, d)) or
                (o3 == 0 and on_segment(c, d, a)) or
                (o4 == 0 and on_segment(c, d, b))):
                return False
    return len(edges) >= 3


def plan_holding_tabs(contour, pass_depths, tab_centers_mm, tab_width_mm, tab_height_mm):
    """Return XYZ preview polylines, one per pass, in millimeters.

    The contour is explicitly closed and is traversed in its supplied direction.
    Centers are distances from its first point along that traversal, in [0, length).
    Z=0 is the stock surface; passes are negative, ordered shallow to deepest,
    and only the final pass is raised. Tabs must be separated, including at the
    seam. With tabs, the contour must be simple (no crossings or retracing),
    and earlier passes must not cut below the tab top. Vertical segments at
    boundaries represent the rectangular transitions.
    """
    def number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('expected finite numbers')
        return float(value)

    try:
        points = [tuple(number(v) for v in point) for point in contour]
        depths = [number(z) for z in pass_depths]
        centers = [number(c) for c in tab_centers_mm]
        width, height = number(tab_width_mm), number(tab_height_mm)
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid preview input') from exc
    if len(points) < 2 or any(len(p) != 2 for p in points) or points[0] != points[-1]:
        raise ValueError('contour must be a closed XY polyline')
    if not depths or any(z >= 0 for z in depths) or any(a <= b for a, b in zip(depths, depths[1:])):
        raise ValueError('pass depths must be negative and strictly descending')
    if width <= 0 or height <= 0 or height >= -depths[-1]:
        raise ValueError('invalid tab width or height')

    # Discard repeated consecutive vertices, not the closing point.
    clean = [points[0]]
    for point in points[1:]:
        if point != clean[-1]:
            clean.append(point)
    lengths = [math.dist(a, b) for a, b in zip(clean, clean[1:])]
    total = sum(lengths)
    if not math.isfinite(total) or total <= 0 or width >= total:
        raise ValueError('invalid contour length or tab width')
    if any(c < 0 or c >= total for c in centers):
        raise ValueError('tab center outside contour')
    if centers and len(depths) > 1:
        tab_top = depths[-1] + height
        # Addition can round the top above an otherwise equal earlier pass.
        tolerance = math.ulp(max(abs(depths[-1]), height))
        if tab_top - depths[-2] > tolerance:
            raise ValueError('previous pass cuts below tab top')
    if centers and not _simple_contour(clean):
        raise ValueError('tabs require a simple closed contour')
    centers.sort()
    tolerance = 8 * math.ulp(total)
    if len(centers) > 1 and any(
        (centers[(i + 1) % len(centers)] + (total if i == len(centers) - 1 else 0)
         - width / 2) - (c + width / 2) <= tolerance
        for i, c in enumerate(centers)
    ):
        raise ValueError('tabs overlap or touch')

    shallow = [[(x, y, z) for x, y in clean] for z in depths[:-1]]
    if not centers:
        return shallow + [[(x, y, depths[-1]) for x, y in clean]]

    cumulative = [0.0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    boundaries = {(c + sign * width / 2) % total for c in centers for sign in (-1, 1)}
    cuts = sorted(set(cumulative) | boundaries)
    result = []
    edge = 0

    def position(distance):
        nonlocal edge
        while edge < len(lengths) - 1 and distance > cumulative[edge + 1]:
            edge += 1
        if distance == cumulative[edge]:
            return clean[edge]
        if distance == cumulative[edge + 1]:
            return clean[edge + 1]
        t = (distance - cumulative[edge]) / lengths[edge]
        a, b = clean[edge], clean[edge + 1]
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    def add(point):
        if not result or point != result[-1]:
            result.append(point)

    for start, end in zip(cuts, cuts[1:]):
        mid = (start + end) / 2
        on_tab = any(min((mid - c) % total, (c - mid) % total) < width / 2 for c in centers)
        z = depths[-1] + height if on_tab else depths[-1]
        x, y = position(start)
        add((x, y, z))
        x, y = position(end)
        add((x, y, z))
    add(result[0])
    return shallow + [result]
