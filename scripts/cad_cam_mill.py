"""Preview rectangular holding tabs on supplied cutter-center contours.

This module does not calculate offsets or produce machine instructions.
"""

from fractions import Fraction
from itertools import groupby
import math


def _length_error_bound(a, b, measured):
    """Bound the error in a positive edge length without rounding a square root."""
    dx, dy = (Fraction(end) - Fraction(start) for start, end in zip(a, b))
    length = Fraction(measured)
    # |true - length| = |true² - length²| / (true + length).
    # The longer coordinate displacement is a lower bound on true.
    return abs(dx * dx + dy * dy - length * length) / (max(abs(dx), abs(dy)) + length)


def _simple_contour(points):
    """Reject crossings, nonadjacent contacts and adjacent retracing."""
    edges = list(zip(points, points[1:]))

    def orientation(a, b, c):
        # Compute from the original coordinates so cancellation and rounded
        # differences cannot turn a crossing into a collinear contact.
        ax, ay = map(Fraction, a)
        bx, by = map(Fraction, b)
        cx, cy = map(Fraction, c)
        x1, y1 = bx - ax, by - ay
        x2, y2 = cx - ax, cy - ay
        cross = x1 * y2 - y1 * x2
        return (cross > 0) - (cross < 0)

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

    Integer inputs must be exactly representable as floats.
    The contour is explicitly closed and is traversed in its supplied direction.
    Centers are distances from its first point along that traversal, in [0, length).
    Z=0 is the stock surface; passes are negative, ordered shallow to deepest,
    and only the final pass is raised. Tabs must be separated, including at the
    seam. With tabs, both the input and rounded XY paths must be simple
    and earlier passes must not cut below the tab top. Vertical segments at
    boundaries represent the rectangular transitions. Tab widths and heights
    must be representable to within a relative error of 1e-9. Boundary
    positions must be accurate to within 1e-9 times the tab width. The
    preview rejects tabs if edge length rounding could exceed that tolerance.
    """
    def number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('expected finite numbers')
        converted = float(value)
        if converted != value:
            raise ValueError('integer input lost precision during conversion')
        return converted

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
    clean = [point for point, _ in groupby(points)]
    lengths = [math.dist(a, b) for a, b in zip(clean, clean[1:])]
    total = sum(lengths)
    if not math.isfinite(total) or total <= 0 or width >= total:
        raise ValueError('invalid contour length or tab width')
    if any(c < 0 or c >= total for c in centers):
        raise ValueError('tab center outside contour')
    tab_top = depths[-1] + height
    if centers and not math.isclose(tab_top - depths[-1], height):
        raise ValueError('tab height lost to rounding')
    if centers and len(depths) > 1:
        # Addition can round the top above an equal decimal pass. Check
        # the available height directly before treating that as an overcut.
        available = depths[-2] - depths[-1]
        allowance = min(math.ulp(depths[-1]), height * 1e-9)
        if height - available > allowance:
            raise ValueError('previous pass cuts below tab top')
    if centers and not _simple_contour(clean):
        raise ValueError('tabs require a simple closed contour')
    centers.sort()
    tolerance = 8 * math.ulp(total)
    if len(centers) == 1 and total - width <= tolerance:
        raise ValueError('tab leaves no full-depth gap')
    if len(centers) > 1 and any(
        (centers[(i + 1) % len(centers)] + (total if i == len(centers) - 1 else 0)
         - width / 2) - (c + width / 2) <= tolerance
        for i, c in enumerate(centers)
    ):
        raise ValueError('tabs overlap or touch')

    shallow = [[(x, y, z) for x, y in clean] for z in depths[:-1]]
    if not centers:
        return shallow + [[(x, y, depths[-1]) for x, y in clean]]

    # Exact sums preserve short offsets, but math.dist can already have
    # rounded each length. Track that uncertainty separately.
    prefixes = [Fraction(0)]
    prefix_errors = [Fraction(0)]
    cumulative = [0.0]
    for a, b, length in zip(clean, clean[1:], lengths):
        prefixes.append(prefixes[-1] + Fraction(length))
        prefix_errors.append(prefix_errors[-1] + _length_error_bound(a, b, length))
        cumulative.append(cumulative[-1] + length)
    # Use the same perimeter for wrapping and the closing vertex even when
    # sum() is more accurate than the running additions above.
    cumulative[-1] = total
    if any(a >= b for a, b in zip(cumulative, cumulative[1:])):
        raise ValueError('contour edge lost to distance rounding')

    transitions = {}
    for center in centers:
        start = (center - width / 2) % total
        end = (center + width / 2) % total
        if start == end or start == total or not math.isfinite(end):
            raise ValueError('tab boundaries lost to rounding')
        transitions[start] = (tab_top, center, -width / 2, -1 if center < width / 2 else 0)
        transitions[end] = (depths[-1], center, width / 2, 1 if center + width / 2 >= total else 0)
    cuts = sorted(set(cumulative).union(transitions))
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

    # A midpoint can round onto a boundary. Apply the exact change of
    # depth at each cut, carrying the last depth around the seam.
    z = transitions[max(transitions)][0]
    boundary_points = []
    # Index runs by their upward transition. A raised prefix belongs to
    # the last run, which starts before the seam and ends after it.
    runs = [[] for _ in centers]
    run = -1
    for distance in cuts:
        x, y = position(distance)
        if result:
            if z == tab_top:
                runs[run].append(math.dist(result[-1][:2], (x, y)))
            add((x, y, z))
        if distance in transitions:
            boundary_points.append((x, y))
            z, center, offset, wrap = transitions[distance]
            # Compare both components in edge-local coordinates. A sideways
            # shift can leave the distance from the edge start almost unchanged.
            local = Fraction(center) + Fraction(offset) - wrap * prefixes[-1] - prefixes[edge]
            fraction = local / Fraction(lengths[edge])
            error = []
            for start, end, emitted in zip(clean[edge], clean[edge + 1], (x, y)):
                intended = fraction * (Fraction(end) - Fraction(start))
                error.append(Fraction(emitted) - Fraction(start) - intended)
            # Charge only the part of the edge traversed to this boundary.
            # A start wrapped backwards uses the suffix from here to the seam.
            edge_error = prefix_errors[edge + 1] - prefix_errors[edge]
            if wrap == -1:
                uncertainty = prefix_errors[-1] - prefix_errors[edge + 1]
                uncertainty += abs(1 - fraction) * edge_error
            else:
                uncertainty = prefix_errors[edge] + wrap * prefix_errors[-1]
                uncertainty += abs(fraction) * edge_error
            remaining = Fraction(width) / 10**9 - uncertainty
            if remaining < 0 or sum(e * e for e in error) > remaining * remaining:
                raise ValueError('tab boundary displaced by rounding')
            if z == tab_top:
                run += 1
        add((x, y, z))
    if any(point == boundary_points[i - 1] for i, point in enumerate(boundary_points)):
        raise ValueError('tab or gap lost to coordinate rounding')
    if any(not math.isclose(math.fsum(parts), width) for parts in runs):
        raise ValueError('tab width distorted by coordinate rounding')
    add(result[0])
    # Even a tiny rounding error can move a tab onto another edge.
    # Collapse only consecutive XY repeats from vertical moves.
    path = [xy for xy, _ in groupby(point[:2] for point in result)]
    if not _simple_contour(path):
        raise ValueError('rounding makes the tabbed contour non-simple')
    return shallow + [result]
