"""Bounded, deterministic waypoint routing for straight wire segments.

All coordinates, box corners, diameter and spacing use the same caller-chosen
unit. Boxes are closed; touching an inflated box counts as a collision. Bounds
are a closed search volume for the wire centreline, not a physical enclosure.
This stage does not fit curves or produce harness files or geometry.
"""
import heapq
import itertools
import math
import sys
from fractions import Fraction
from functools import cache


class RouteError(RuntimeError):
    """A route cannot be found within the supplied grid and resource limit."""


def _point(value):
    try:
        result = tuple(float(x) for x in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('expected a finite 3D point') from exc
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError('expected a finite 3D point')
    return result


def _box(value):
    try:
        lo, hi = value
    except (TypeError, ValueError) as exc:
        raise ValueError('expected two box corners') from exc
    lo, hi = _point(lo), _point(hi)
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError('box minimum exceeds maximum')
    return lo, hi


def _intersects(a, b, box):
    """Slab intersection for the complete closed segment, including endpoints."""
    lo, hi = box
    first, last = Fraction(0), Fraction(1)
    for i in range(3):
        # Reject separated projections cheaply, then compare slab times
        # exactly for the supplied floating-point coordinates. Rounded times
        # can otherwise turn a closed corner contact into a near miss.
        if max(a[i], b[i]) < lo[i] or min(a[i], b[i]) > hi[i]:
            return False
        origin = Fraction(a[i])
        delta = Fraction(b[i]) - origin
        if delta == 0:
            continue
        else:
            t1, t2 = (Fraction(lo[i]) - origin) / delta, (Fraction(hi[i]) - origin) / delta
            first, last = max(first, min(t1, t2)), min(last, max(t1, t2))
            if first > last:
                return False
    return True


def route_waypoints(start, end, *, anchors=(), wire_diameter, grid_spacing,
                    obstacles=(), bounds=None, max_nodes=250000):
    """Return ordered collision-free points or raise RouteError on exhaustion.

    Obstacles are pairs of minimum and maximum corners, inflated by half the
    wire diameter along each axis. Grid edges and off-grid connector approaches
    are checked as complete segments. Optional bounds restrict the centreline;
    otherwise a finite volume around all points and boxes is constructed.
    max_nodes limits both grid volume and the number of expanded nodes per leg.
    A failed search does not prove that a continuous-space route is impossible.
    """
    points = [_point(start), *(_point(p) for p in anchors), _point(end)]
    try:
        diameter, spacing = float(wire_diameter), float(grid_spacing)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('diameter and spacing must be finite numbers') from exc
    if not math.isfinite(diameter) or diameter < 0 or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('diameter must be nonnegative and spacing positive')
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise ValueError('max_nodes must be a positive integer')
    # Preserve even subnormal half-diameters and faces between float values.
    radius = Fraction(diameter) / 2
    boxes = []
    for item in obstacles:
        lo, hi = _box(item)
        inflated = (tuple(Fraction(x) - radius for x in lo),
                    tuple(Fraction(x) + radius for x in hi))
        if any(abs(x) > sys.float_info.max for corner in inflated for x in corner):
            raise ValueError('inflated box exceeds finite coordinates')
        boxes.append(inflated)
    if bounds is None:
        extents = points + [corner for box in boxes for corner in box]
        low = tuple(min(p[i] for p in extents) - 2 * spacing for i in range(3))
        high = tuple(max(p[i] for p in extents) + 2 * spacing for i in range(3))
    else:
        low, high = _box(bounds)
    if not all(math.isfinite(x) for x in low + high):
        raise RouteError('search bounds exceed finite coordinates')
    if any(any(p[i] < low[i] or p[i] > high[i] for i in range(3)) for p in points):
        raise RouteError('connector or anchor outside search bounds')
    if any(any(_intersects(p, p, box) for box in boxes) for p in points):
        raise RouteError('connector or anchor intersects an inflated obstacle')
    # Keep grid indices exact even when the span exceeds the float range.
    origin = tuple(map(Fraction, low))
    step_size = Fraction(spacing)

    def grid_index(x, axis):
        return (Fraction(x) - origin[axis]) / step_size

    sizes = tuple(math.floor(grid_index(x, i)) + 1 for i, x in enumerate(high))
    if math.prod(sizes) > max_nodes:
        raise RouteError('search volume exceeds node limit')

    @cache
    def coordinate(axis, index):
        # The offset alone may overflow. Round only the final coordinate.
        return float(origin[axis] + index * step_size)

    def position(node):
        return tuple(coordinate(i, n) for i, n in enumerate(node))

    def clear(a, b):
        return not any(_intersects(a, b, box) for box in boxes)

    def adjacent(point):
        choices = []
        for i in range(3):
            v = grid_index(point[i], i)
            choices.append(sorted({n for n in (math.floor(v), math.ceil(v)) if 0 <= n < sizes[i]}))
        return [n for n in itertools.product(*choices) if clear(point, position(n))]

    def scaled_difference(x, y):
        delta = x - y
        if math.isfinite(delta):
            return delta / spacing
        return float((Fraction(x) - Fraction(y)) / step_size)

    def distance(a, b):
        # Keep all A* costs in grid steps. Even a single connector can
        # overflow if its norm is computed before scaling.
        return math.hypot(*(scaled_difference(x, y) for x, y in zip(a, b)))

    def leg(start_point, end_point):
        if start_point == end_point:
            return [start_point, end_point]
        starts, ends = adjacent(start_point), set(adjacent(end_point))
        queue, costs, parents = [], {}, {}
        for node in starts:
            cost = distance(start_point, position(node))
            costs[node], parents[node] = cost, None
            heapq.heappush(queue, (cost + distance(position(node), end_point), cost, node))
        best_goal, best_cost, expanded = None, math.inf, 0
        while queue:
            estimate, cost, node = heapq.heappop(queue)
            if cost != costs.get(node):
                continue
            if estimate >= best_cost:
                break
            expanded += 1
            if expanded > max_nodes:
                raise RouteError('search exhausted node limit')
            p = position(node)
            if node in ends:
                candidate = cost + distance(p, end_point)
                if candidate < best_cost:
                    best_goal, best_cost = node, candidate
            for axis in range(3):
                for step in (-1, 1):
                    neighbor = list(node)
                    neighbor[axis] += step
                    if not 0 <= neighbor[axis] < sizes[axis]:
                        continue
                    neighbor = tuple(neighbor)
                    new_cost = cost + 1
                    if new_cost < costs.get(neighbor, math.inf) and clear(p, position(neighbor)):
                        costs[neighbor], parents[neighbor] = new_cost, node
                        heapq.heappush(queue, (new_cost + distance(position(neighbor), end_point), new_cost, neighbor))
        if best_goal is None:
            raise RouteError('no route found within search volume')
        nodes = []
        while best_goal is not None:
            nodes.append(position(best_goal))
            best_goal = parents[best_goal]
        raw = [start_point, *reversed(nodes), end_point]
        # Check each replacement too: floating-point collinearity can underflow.
        # The caller retains each leg's endpoints.
        simplified = []
        for p in raw:
            if simplified and p == simplified[-1]:
                continue
            while len(simplified) >= 2:
                a, b = simplified[-2:]
                ab = tuple(b[i] - a[i] for i in range(3))
                bc = tuple(p[i] - b[i] for i in range(3))
                cross = (ab[1]*bc[2]-ab[2]*bc[1], ab[2]*bc[0]-ab[0]*bc[2], ab[0]*bc[1]-ab[1]*bc[0])
                if (cross != (0, 0, 0) or sum(ab[i]*bc[i] for i in range(3)) <= 0
                        or not clear(a, p)):
                    break
                simplified.pop()
            simplified.append(p)
        return simplified

    result = [points[0]]
    for a, b in zip(points, points[1:]):
        part = leg(a, b)
        result.extend(part[1:])
    return result
