"""Deterministic single-actor XZ grid routing around Scene3D world AABBs.

Inputs and output points are (x, z) in meters, in the canonical Y-up world.
Obstacles are Scene3D bounds dictionaries with three-component minimum and
maximum. Bounds are (min_x, min_z, max_x, max_z) for the actor's center;
wall contact counts as collision. This is a bounded lattice approximation,
not a continuous-space completeness guarantee. A no-route result can therefore
also mean that the selected resolution cannot represent a passage.
"""
from dataclasses import dataclass
from fractions import Fraction
import heapq
import math

MAX_CELLS = 250_000


@dataclass(frozen=True)
class RouteResult:
    status: str
    path: tuple
    grid_cost: float | None


def _numbers(value, count, label):
    try:
        if len(value) != count or any(type(x) not in (int, float) for x in value):
            raise ValueError
        values = tuple(float(x) for x in value)
        if any(not math.isfinite(x) or x != original for x, original in zip(values, value)):
            raise ValueError
        return values
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{label} must contain {count} finite numbers exactly representable as floats') from None


def _clear(a, b, walls):
    """Closed segment against closed inflated rectangles (slab intersection)."""
    for rect in walls:
        x0, z0, x1, z1 = rect
        # Reject disjoint bounds before computing exact crossing times.
        if ((a[0] < x0 and b[0] < x0) or (a[0] > x1 and b[0] > x1)
                or (a[1] < z0 and b[1] < z0) or (a[1] > z1 and b[1] > z1)):
            continue
        low, high = 0, 1
        for p, q, lo, hi in zip(a, b, rect[:2], rect[2:]):
            if p == q:
                # The bounds check already placed this coordinate in the slab.
                continue
            p, q, lo, hi = map(Fraction, (p, q, lo, hi))
            u, v = sorted(((lo-p)/(q-p), (hi-p)/(q-p)))
            low, high = max(low, u), min(high, v)
            if low > high:
                break
        else:
            return False
    return True


def route(start, goal, bounds, obstacles, *, cell_size=1.0, clearance=0.0):
    """Plan a route; return status 'ok' or 'no-route' and a smoothed path.

    grid_cost measures the unsmoothed lattice path including endpoint connectors.
    Invalid input, integers that would round during float conversion, grids
    exceeding MAX_CELLS and overflowing route costs raise ValueError.
    Exact endpoints connect to visible corners of their enclosing grid square. Diagonal moves
    require both adjacent axial nodes and all traversed segments to be clear.
    """
    start = _numbers(start, 2, 'start')
    goal = _numbers(goal, 2, 'goal')
    bounds = _numbers(bounds, 4, 'bounds')
    cell_size, clearance = _numbers((cell_size, clearance), 2, 'cell size and clearance')
    x0, z0, x1, z1 = bounds
    if cell_size <= 0 or clearance < 0 or x0 > x1 or z0 > z1:
        raise ValueError('Invalid bounds, cell size or clearance')
    if not all(x0 <= p[0] <= x1 and z0 <= p[1] <= z1 for p in (start, goal)):
        raise ValueError('Endpoints must be within bounds')
    origin = (Fraction(x0), Fraction(z0))
    step = Fraction(cell_size)

    def grid_position(p):
        # Round only after subtracting and dividing the exact input values.
        return tuple((Fraction(v)-o)/step for v, o in zip(p, origin))

    nx, nz = (math.floor(n)+1 for n in grid_position((x1, z1)))
    if nx * nz > MAX_CELLS:
        raise ValueError('Grid exceeds cell budget')
    margin = Fraction(clearance)
    walls = []
    try:
        for obstacle in obstacles:
            lo = _numbers(obstacle['minimum'], 3, 'obstacle minimum')
            hi = _numbers(obstacle['maximum'], 3, 'obstacle maximum')
            if any(a > b for a, b in zip(lo, hi)):
                raise ValueError('Inverted obstacle bounds')
            # Rounding an inflated face can turn corner contact into a gap.
            rect = (Fraction(lo[0]) - margin, Fraction(lo[2]) - margin,
                    Fraction(hi[0]) + margin, Fraction(hi[2]) + margin)
            try:
                for face in rect:
                    float(face)  # Preserve the finite world-coordinate limit.
            except OverflowError:
                raise ValueError('Inflated obstacle overflow') from None
            walls.append(rect)
    except (KeyError, TypeError):
        raise ValueError('Invalid obstacles') from None
    walls = tuple(walls)
    no_route = RouteResult('no-route', (), None)
    if not _clear(start, start, walls) or not _clear(goal, goal, walls):
        return no_route

    if start == goal:
        return RouteResult('ok', (start,), 0.0)

    def point(node):
        x, z = x0 + node[0]*cell_size, z0 + node[1]*cell_size
        # A large offset can overflow before adding a negative origin.
        if not math.isfinite(x):
            x = float(origin[0] + node[0]*step)
        if not math.isfinite(z):
            z = float(origin[1] + node[1]*step)
        return min(x1, x), min(z1, z)

    def shortcut_clear(a, b):
        pa, na = a
        pb, nb = b
        if not _clear(pa, pb, walls):
            return False
        # Generated points can round away from their lattice positions.
        # Neither representation may hide a blocked diagonal crossing.
        world_a, world_b = grid_position(pa), grid_position(pb)
        if not corners_clear(world_a, world_b):
            return False
        aa = world_a if na is None else na
        bb = world_b if nb is None else nb
        return (aa == world_a and bb == world_b) or corners_clear(aa, bb)

    def corners_clear(aa, bb):
        # Crossing both half-step boundaries at once requires two clear side nodes.
        crossings = []
        for axis, count in enumerate((nx, nz)):
            delta = bb[axis] - aa[axis]
            events = {}
            if delta:
                first = max(0, math.floor(min(aa[axis], bb[axis])))
                last = min(count-2, math.floor(max(aa[axis], bb[axis])))
                for index in range(first, last+1):
                    t = (Fraction(2*index+1, 2)-aa[axis])/delta
                    if 0 < t < 1:
                        events[t] = index
            crossings.append(events)
        for t in crossings[0].keys() & crossings[1].keys():
            x, z = crossings[0][t], crossings[1][t]
            sides = (((x, z+1), (x+1, z)) if (bb[0]-aa[0])*(bb[1]-aa[1]) > 0
                     else ((x, z), (x+1, z+1)))
            for node in sides:
                p = point(node)
                if not _clear(p, p, walls):
                    return False
        return True

    def endpoint(p):
        # Preserve lattice identity when an endpoint is exactly a generated node.
        indices = tuple(map(round, grid_position(p)))
        if 0 <= indices[0] < nx and 0 <= indices[1] < nz and point(indices) == p:
            return (p, indices)
        return (p, None)

    def connectors(p):
        waypoint = endpoint(p)
        fx, fz = waypoint[1] if waypoint[1] is not None else grid_position(p)
        nodes = sorted({(x, z) for x in (math.floor(fx), math.ceil(fx))
                        for z in (math.floor(fz), math.ceil(fz))
                        if 0 <= x < nx and 0 <= z < nz})
        return {n: math.dist(p, point(n)) for n in nodes
                if shortcut_clear(waypoint, (point(n), n))}

    starts, goals = connectors(start), connectors(goal)
    if not starts or not goals:
        return no_route
    # A goal connector is a virtual final edge. Euclidean distance to the exact
    # goal is an admissible and consistent heuristic for this augmented graph.
    distances, parent, queue = {}, {}, []
    for node, cost in starts.items():
        distances[node] = cost
        parent[node] = None
        heapq.heappush(queue, (cost + math.dist(point(node), goal), cost, node))
    best_cost, best_node = math.inf, None
    while queue:
        estimate, cost, node = heapq.heappop(queue)
        if cost != distances.get(node):
            continue
        if estimate > best_cost:
            break
        if node in goals and (best_node is None or cost + goals[node] < best_cost):
            best_cost, best_node = cost + goals[node], node
        p = point(node)
        for dx, dz in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            nxt = (node[0]+dx, node[1]+dz)
            if not (0 <= nxt[0] < nx and 0 <= nxt[1] < nz):
                continue
            q = point(nxt)
            if not _clear(p, q, walls):
                continue
            if dx and dz and (not _clear(point((node[0]+dx, node[1])), point((node[0]+dx, node[1])), walls)
                              or not _clear(point((node[0], node[1]+dz)), point((node[0], node[1]+dz)), walls)):
                continue
            candidate = cost + math.dist(p, q)
            # Infinity still means reachable. A cheaper path may arrive later.
            if nxt not in distances or candidate < distances[nxt]:
                distances[nxt], parent[nxt] = candidate, node
                heapq.heappush(queue, (candidate + math.dist(q, goal), candidate, nxt))
    if best_node is None:
        return no_route
    if not math.isfinite(best_cost):
        raise ValueError('Route cost overflow')
    nodes = []
    while best_node is not None:
        nodes.append((point(best_node), best_node))
        best_node = parent[best_node]
    raw = [endpoint(start)] + list(reversed(nodes)) + [endpoint(goal)]

    # Greedily retain the furthest visible later waypoint.
    path = [start]
    i = 0
    while i < len(raw)-1:
        j = len(raw)-1
        while j > i+1 and not shortcut_clear(raw[i], raw[j]):
            j -= 1
        if raw[j][0] != path[-1]:
            path.append(raw[j][0])
        i = j
    return RouteResult('ok', tuple(path), best_cost)
