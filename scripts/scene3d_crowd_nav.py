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
from functools import cache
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

    @cache
    def coordinate(axis, index):
        # Match grid_position by rounding only the final world coordinate.
        return float(origin[axis] + index * step)

    def point(node):
        return coordinate(0, node[0]), coordinate(1, node[1])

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


@dataclass(frozen=True)
class ActorTrajectory:
    """One actor's stable identifier and sampled root positions in meters."""
    actor_id: str
    times: tuple
    positions: tuple


@dataclass(frozen=True)
class CrowdResult:
    """Bounded simultaneous plan; status is ok or a documented failure code."""
    status: str
    actors: tuple
    reason: str | None = None


def _segment_distance_sq(a, b, c, d):
    """Minimum distance squared between two closed 2D segments."""
    # Relative motion of two actors is a single segment from a-c to b-d.
    r0 = (a[0]-c[0], a[1]-c[1])
    rv = (b[0]-a[0] - (d[0]-c[0]), b[1]-a[1] - (d[1]-c[1]))
    denom = rv[0]*rv[0] + rv[1]*rv[1]
    t = 0.0 if denom == 0 else max(0.0, min(1.0, -(r0[0]*rv[0]+r0[1]*rv[1])/denom))
    return (r0[0]+t*rv[0])**2 + (r0[1]+t*rv[1])**2


def _expanded_rectangles(obstacles, radius):
    """Return conservative axis-aligned XZ obstacle expansions."""
    rects = []
    for obstacle in obstacles:
        lo = _numbers(obstacle['minimum'], 3, 'obstacle minimum')
        hi = _numbers(obstacle['maximum'], 3, 'obstacle maximum')
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError('Inverted obstacle bounds')
        rects.append((lo[0]-radius, lo[2]-radius, hi[0]+radius, hi[2]+radius))
    return tuple(rects)


def simulate(actors, bounds, obstacles, *, dt, max_steps, cell_size=1.0):
    """Plan deterministic bounded multi-actor motion in canonical XZ meters.

    ``actors`` is an iterable of mappings with ``id``, ``start``, ``goal``,
    ``radius`` and ``max_speed``. Returns ``CrowdResult`` with status ``ok``,
    ``infeasible-start``, ``no-route`` or ``step-budget``. Each successful
    trajectory contains the initial pose and one pose at every ``dt`` sample
    through arrival. Collision tests cover each complete swept time interval.
    Obstacle inflation uses a conservative rectangle expansion by actor radius.
    Actor iteration is sorted by stable ID, independent of caller input order.
    """
    dt, = _numbers((dt,), 1, 'dt')
    if dt <= 0 or type(max_steps) is not int or max_steps < 0:
        raise ValueError('dt must be positive and max_steps a nonnegative integer')
    try:
        items = list(actors)
        parsed = []
        ids = set()
        for item in items:
            actor_id = item['id']
            if not isinstance(actor_id, str) or not actor_id or actor_id in ids:
                raise ValueError
            ids.add(actor_id)
            start = _numbers(item['start'], 2, 'start')
            goal = _numbers(item['goal'], 2, 'goal')
            radius, speed = _numbers((item['radius'], item['max_speed']), 2, 'radius and speed')
            if radius <= 0 or speed <= 0:
                raise ValueError
            parsed.append((actor_id, start, goal, radius, speed))
    except (KeyError, TypeError, ValueError):
        raise ValueError('Invalid actor records') from None
    parsed.sort(key=lambda actor: actor[0])
    if not parsed:
        return CrowdResult('ok', ())
    bounds_values = _numbers(bounds, 4, 'bounds')
    bx0, bz0, bx1, bz1 = bounds_values
    if bx0 > bx1 or bz0 > bz1:
        raise ValueError('Invalid bounds')
    expanded = [_expanded_rectangles(obstacles, item[3]) for item in parsed]
    starts = [item[1] for item in parsed]
    for i, item in enumerate(parsed):
        p = item[1]
        if not (bx0 <= p[0] <= bx1 and bz0 <= p[1] <= bz1) or not _clear(p, p, expanded[i]):
            return CrowdResult('infeasible-start', (), 'Start is outside bounds or intersects an expanded obstacle')
        goal = item[2]
        if not (bx0 <= goal[0] <= bx1 and bz0 <= goal[1] <= bz1):
            return CrowdResult('no-route', (), 'Goal is outside bounds')
    for i, a in enumerate(parsed):
        for b in parsed[i+1:]:
            if math.dist(a[1], b[1]) < a[3]+b[3]:
                return CrowdResult('infeasible-start', (), 'Actor starts overlap')
    paths = []
    for actor_id, start, goal, radius, speed in parsed:
        result = route(start, goal, bounds, obstacles, cell_size=cell_size, clearance=radius)
        if result.status != 'ok':
            return CrowdResult('no-route', (), 'Goal is unreachable')
        paths.append(result.path)
    positions = list(starts)
    traces = [[p] for p in starts]
    arrived = [p == item[2] for p, item in zip(positions, parsed)]
    route_indices = [1 for _ in parsed]

    # Candidate headings provide deterministic reciprocal separation choices.
    # Stable actors get opposite passing-side preferences. Keeping this choice
    # tied to sorted IDs prevents input order from changing a crossing solution
    # and avoids frame-to-frame left/right oscillation near a symmetric pass.
    side_preferences = (1 if i % 2 == 0 else -1 for i in range(len(parsed)))
    side_preferences = tuple(side_preferences)
    for step_index in range(max_steps):
        if all(arrived):
            break
        proposals = []
        candidate_sets = []
        for i, (actor_id, start, goal, radius, speed) in enumerate(parsed):
            if arrived[i]:
                proposals.append(positions[i])
                candidate_sets.append((positions[i],))
                continue
            while (route_indices[i] < len(paths[i])-1 and
                   math.dist(positions[i], paths[i][route_indices[i]]) <= 1e-9):
                route_indices[i] += 1
            target = paths[i][route_indices[i]]
            dx, dz = target[0]-positions[i][0], target[1]-positions[i][1]
            length = math.hypot(dx, dz)
            if length <= 1e-10:
                proposals.append(positions[i]); candidate_sets.append((positions[i],)); continue
            step_len = min(speed*dt, length)
            base = math.atan2(dz, dx)
            side = side_preferences[i]
            angles = (0, side*math.pi/6, -side*math.pi/6,
                      side*math.pi/3, -side*math.pi/3,
                      side*math.pi/2, -side*math.pi/2, math.pi,
                      side*2*math.pi/3, -side*2*math.pi/3)
            options = [(positions[i][0]+step_len*math.cos(base+a),
                        positions[i][1]+step_len*math.sin(base+a)) for a in angles]
            # A waypoint inside this actor's movement budget is a legal exact
            # candidate. This prevents repeatedly steering around a vertex
            # without ever landing on it.
            if length <= speed*dt+1e-10:
                options.insert(0, target)
            if math.dist(positions[i], goal) <= speed*dt+1e-10:
                options.insert(0, goal)
            # Include waiting, so a safe yielding solution is always available.
            options.append(positions[i])
            candidate_sets.append(tuple(options))
            walls = _expanded_rectangles(obstacles, radius)
            choice = None
            for candidate in options:
                if not _clear(positions[i], candidate, walls):
                    continue
                # Earlier actors have already selected simultaneous trajectories.
                # Do not freeze later actors at their old poses here: that can
                # forbid the coordinated sidestep needed for two actors to pass.
                if any(_segment_distance_sq(positions[i], candidate, positions[j], proposals[j])
                       < (radius+parsed[j][3])**2 - 1e-12 for j in range(len(proposals))):
                    continue
                choice = candidate
                break
            if choice is None:
                choice = positions[i]
            proposals.append(choice)
        # Resolve each conflict jointly. Both actors can choose a sidestep in
        # the same frame, which is necessary when neither can yield safely to
        # a frozen counterpart. Stable IDs and candidate order break ties.
        for _ in range(max(1, len(parsed))):
            changed = False
            for i in range(len(parsed)):
                for j in range(i):
                    minimum = parsed[i][3]+parsed[j][3]
                    if _segment_distance_sq(positions[i], proposals[i], positions[j], proposals[j]) >= minimum**2-1e-12:
                        continue
                    wi = _expanded_rectangles(obstacles, parsed[i][3])
                    wj = _expanded_rectangles(obstacles, parsed[j][3])
                    best = None
                    for ai, a in enumerate(candidate_sets[i]):
                        if not _clear(positions[i], a, wi):
                            continue
                        for aj, b in enumerate(candidate_sets[j]):
                            if not _clear(positions[j], b, wj):
                                continue
                            if _segment_distance_sq(positions[i], a, positions[j], b) < minimum**2-1e-12:
                                continue
                            # First minimize total steering deflection; wait is
                            # last in each candidate set and naturally penalized.
                            score = ai+aj
                            if best is None or score < best[0]:
                                best = (score, a, b)
                    if best is not None:
                        proposals[i], proposals[j] = best[1], best[2]
                        changed = True
            if not changed:
                break
        # Fail closed if a multi-pair resolution cycle could not produce a
        # globally safe frame. Current poses were validated on the preceding
        # frame, so holding every actor preserves safety and the step budget
        # reports the unresolved deadlock explicitly.
        unsafe_frame = any(
            _segment_distance_sq(positions[i], proposals[i], positions[j], proposals[j]) <
            (parsed[i][3]+parsed[j][3])**2-1e-12
            for i in range(len(parsed)) for j in range(i))
        if unsafe_frame:
            proposals = list(positions)
        positions = proposals
        for i, item in enumerate(parsed):
            traces[i].append(positions[i])
            while (route_indices[i] < len(paths[i])-1 and
                   math.dist(positions[i], paths[i][route_indices[i]]) <= 1e-9):
                route_indices[i] += 1
            if math.dist(positions[i], item[2]) <= 1e-9:
                arrived[i] = True
    if not all(arrived):
        return CrowdResult('step-budget', (), 'Actors did not all arrive within max_steps')
    output = tuple(ActorTrajectory(item[0], tuple(k*dt for k in range(len(traces[i]))), tuple(traces[i]))
                   for i, item in enumerate(parsed))
    return CrowdResult('ok', output)
