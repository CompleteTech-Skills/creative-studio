"""Preview rectangular holding tabs on supplied cutter-center contours.

This module does not calculate offsets or produce machine instructions.
"""

import math


def plan_holding_tabs(contour, pass_depths, tab_centers_mm, tab_width_mm, tab_height_mm):
    """Return XYZ preview polylines, one per pass, in millimeters.

    The contour is explicitly closed and is traversed in its supplied direction.
    Centers are distances from its first point along that traversal, in [0, length).
    Z=0 is the stock surface; passes are negative, ordered shallow to deepest,
    and only the final pass is raised. Tabs must be separated, including at the
    seam. Vertical segments at boundaries represent the rectangular transitions.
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
    centers.sort()
    if centers and any((centers[(i + 1) % len(centers)] - c) % total <= width
                       for i, c in enumerate(centers) if len(centers) > 1):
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
