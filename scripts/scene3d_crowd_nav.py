"""Deterministic multi-actor walking paths across one flat Scene3D floor.

`plan_crowd` finds an A* route per agent on an XZ occupancy grid, pulls it taut,
then advances every agent at one step per output frame under reciprocal
velocity-obstacle (ORCA) constraints. A step is accepted only after
the straight motion between both frames is checked, so linear playback of the
result keeps the reported clearances. Coordinates are canonical: right-handed,
+Y up, +Z forward, meters. Static obstacles are world axis-aligned boxes.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from animation3d_contracts import KINDS, validate_contract
from animation3d_time import rate
from rig_errors import require

MAX_AGENTS = 64
MAX_FRAMES = 10_000
MAX_OBSTACLES = 10_000          # listed; at most MAX_BLOCKING of them may stand in the way
MAX_BLOCKING = 1024
MAX_CELLS = 1_048_576
MAX_SEARCH_CELLS = 4_000_000    # A* expansions over one whole plan, re-routes included
MAX_COORDINATE_M = 1e5
# Nodes that carry no surface to walk into; a group's children are judged themselves.
NON_SOLID = frozenset(('root', 'group', 'camera', 'light', 'environment_volume', 'socket', 'constraint_target', 'locator'))
_AGENT_KEYS = {'id', 'start_m', 'goal_m', 'agent_radius_m', 'max_speed_mps'}
_EPSILON = 1e-9
_STOP_SECONDS = .4              # braking time from full speed at the goal
_HORIZON_SECONDS = 2.           # how far ahead agents avoid each other
_DRIFT_RAD = .6                 # most sideways drift in a crowd, always the same way round
_JAM_SECONDS = .75              # without progress before an agent may lead
_LEAD_SECONDS = 4.75


def _require(condition, message, code='CROWD_INPUT', **details):
    require(condition, code, message, stage='scene3d-crowd', **details)


def _number(value, name, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
             f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


def _point(value, name):
    _require(isinstance(value, (list, tuple)) and len(value) == 3, f'{name} must be [x,y,z] meters.')
    return tuple(_number(x, name, -MAX_COORDINATE_M, MAX_COORDINATE_M) for x in value)


def _identifier(value, name, seen):
    _require(isinstance(value, str) and 0 < len(value) <= 128 and value not in seen,
             f'{name} needs unique IDs of 1..128 characters.')
    seen.add(value)
    return value


# Static geometry -----------------------------------------------------------

class _Boxes:
    """XZ footprints of the obstacles that stand in the walking space."""

    def __init__(self, rows):
        self.rows = rows
        self.low = np.array([(x0, z0) for x0, z0, _, _ in rows], dtype=float).reshape(-1, 2)
        self.high = np.array([(x1, z1) for _, _, x1, z1 in rows], dtype=float).reshape(-1, 2)
        self.corners = np.array([(x, z) for x0, z0, x1, z1 in rows for x in (x0, x1) for z in (z0, z1)],
                                dtype=float).reshape(-1, 2)

    def clearance(self, a, b):
        """Exact distance between a segment and the nearest box; 0 means contact."""
        if not self.rows:
            return math.inf
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        delta = b-a
        delta[np.abs(delta) < 1e-12] = 0        # shorter than any step; dividing by it could overflow
        # Slab test: the segment parameter interval inside both axis ranges.
        enter, leave = np.zeros(len(self.rows)), np.ones(len(self.rows))
        for axis in (0, 1):
            if delta[axis] == 0:
                outside = (a[axis] < self.low[:, axis]) | (a[axis] > self.high[:, axis])
                enter[outside], leave[outside] = 1., 0.
            else:
                first, second = (self.low[:, axis]-a[axis])/delta[axis], (self.high[:, axis]-a[axis])/delta[axis]
                enter, leave = np.maximum(enter, np.minimum(first, second)), np.minimum(leave, np.maximum(first, second))
        if np.any(enter <= leave):
            return 0.
        # Otherwise the nearest pair includes a segment end or a box corner.
        ends = np.stack((a, b))[:, None]
        gaps = np.maximum(np.maximum(self.low-ends, ends-self.high), 0)
        nearest = float(np.hypot(gaps[..., 0], gaps[..., 1]).min())
        square = float(delta @ delta)
        if square:
            offsets = self.corners-a
            t = np.minimum(np.maximum(offsets @ delta/square, 0), 1)
            misses = offsets-t[:, None]*delta
            nearest = min(nearest, float(np.hypot(misses[:, 0], misses[:, 1]).min()))
        return nearest


def scene_obstacles(graph, *, exclude=()):
    """World AABBs of the visible solid nodes of a `scene3d_graph.SceneGraph`.

    `exclude` lists nodes to leave out together with their descendants: the walking
    actors, and any node whose box is not a usable obstacle, such as a room modeled
    as one mesh. A solid node without known bounds is refused, never skipped.
    """
    nodes = {node['id']: node for node in graph.document()['nodes']}
    _require(isinstance(exclude, (list, tuple, set, frozenset)) and all(isinstance(i, str) and i in nodes for i in exclude),
             'exclude must list existing node IDs.')
    result = []
    for identifier, state in graph.evaluate_base().items():
        cursor = identifier
        while cursor is not None and cursor not in exclude:
            cursor = nodes[cursor]['parent']
        if cursor is not None or nodes[identifier]['type'] in NON_SOLID or not state['render_visible']:
            continue
        _require(state['own_world_bounds'] is not None, 'A solid node has no known bounds.', 'CROWD_BOUNDS',
                 asset=identifier, correction='Give the node or its asset bounds, or exclude the node.')
        result.append(dict(id=identifier, **state['own_world_bounds']))
    return result


def _blocking_rows(obstacles, low_y, high_y):
    """Footprints (min_x, min_z, max_x, max_z) of the boxes that reach into the walking height."""
    _require(isinstance(obstacles, (list, tuple)) and len(obstacles) <= MAX_OBSTACLES,
             f'obstacles must be a list of at most {MAX_OBSTACLES} boxes.')
    rows, seen = [], set()
    for item in obstacles:
        _require(isinstance(item, dict) and set(item) == {'id', 'minimum', 'maximum'},
                 'Each obstacle needs exactly id, minimum and maximum.')
        name = _identifier(item['id'], 'obstacles', seen)
        low, high = _point(item['minimum'], 'minimum'), _point(item['maximum'], 'maximum')
        _require(all(a <= b for a, b in zip(low, high)), 'Obstacle bounds are inverted.', asset=name)
        if high[1] > low_y and low[1] < high_y:
            rows.append((low[0], low[2], high[0], high[2]))
    return rows


# Route planning ------------------------------------------------------------

class _Grid:
    """Cells whose whole square keeps one clearance from every obstacle and wall."""

    def __init__(self, boxes, area, cell, radius):
        (x0, z0, x1, z1), self.boxes, self.cell, self.radius = area, boxes, cell, radius
        # Routes keep a little more room than walkers need, so a nudge off the route is harmless.
        self.clearance = clearance = 1.05*radius
        self.area = area
        self.origin = x0, z0
        self.shape = max(1, math.ceil((x1-x0)/cell)), max(1, math.ceil((z1-z0)/cell))
        _require(self.shape[0]*self.shape[1] <= MAX_CELLS, 'The walking area needs too many grid cells.', 'CROWD_LIMIT',
                 expected=MAX_CELLS, observed=self.shape[0]*self.shape[1], correction='Set a smaller bounds_m or a larger cell_m.')
        columns, rows = self.shape
        left, near = x0+np.arange(columns)*cell, z0+np.arange(rows)*cell
        free = (((left >= x0+clearance) & (left+cell <= x1-clearance))[:, None]
                & ((near >= z0+clearance) & (near+cell <= z1-clearance))[None, :])
        for low, high in zip(boxes.low, boxes.high):
            dx = np.maximum(np.maximum(low[0]-(left+cell), left-high[0]), 0)
            dz = np.maximum(np.maximum(low[1]-(near+cell), near-high[1]), 0)
            i, j = np.flatnonzero(dx < clearance), np.flatnonzero(dz < clearance)
            if len(i) and len(j):
                window = np.ix_(i, j)
                free[window] &= np.hypot(dx[i][:, None], dz[j][None, :]) >= clearance
        self.free, self.padded = free, np.pad(free, 1).tobytes()

    def center(self, node):
        return self.origin[0]+(node[0]+.5)*self.cell, self.origin[1]+(node[1]+.5)*self.cell

    def clear(self, a, b, clearance):
        x0, z0, x1, z1 = self.area
        margin = clearance-_EPSILON
        return (all(x0+margin <= x <= x1-margin and z0+margin <= z <= z1-margin for x, z in (a, b))
                and self.boxes.clearance(a, b) >= margin)

    def entry(self, point):
        """The free cell to route from: the point's own, or the nearest one in a clear line."""
        i, j = (min(max(int((point[k]-self.origin[k])//self.cell), 0), self.shape[k]-1) for k in (0, 1))
        if self.free[i, j]:
            return i, j
        reach = 2+math.ceil(2*self.clearance/self.cell)
        near = [(math.dist(point, self.center((a, b))), a, b)
                for a in range(max(0, i-reach), min(self.shape[0], i+reach+1))
                for b in range(max(0, j-reach), min(self.shape[1], j+reach+1)) if self.free[a, b]]
        return next(((a, b) for _, a, b in sorted(near) if self.clear(point, self.center((a, b)), self.radius)), None)

    def search(self, start, goal, budget):
        """8-connected A*; a diagonal needs both side cells free. Ties break by cell order."""
        width, diagonal = self.shape[1]+2, math.sqrt(2)
        goal_i, goal_j = goal[0]+1, goal[1]+1
        # Cells are numbered in a grid with a blocked rim, so no neighbor needs a range check.
        free, target = self.padded, goal_i*width+goal_j
        moves = [(di*width+dj, di*width, dj, diagonal if di and dj else 1.)
                 for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        first = (start[0]+1)*width+start[1]+1
        cost, parent, closed, queue = {first: 0.}, {}, set(), [(0., first)]
        while queue:
            _, node = heapq.heappop(queue)
            if node in closed:
                continue
            closed.add(node)
            if node == target:
                break
            if len(closed) > budget[0]:
                _require(False, 'Route search exceeds its work budget.', 'CROWD_LIMIT',
                         correction='Use fewer agents, a smaller area or a larger cell_m.')
            spent = cost[node]
            for move, side, other, length in moves:
                near = node+move
                if free[near] and free[node+side] and free[node+other] and spent+length < cost.get(near, math.inf)-_EPSILON:
                    cost[near], parent[near] = spent+length, node
                    i, j = divmod(near, width)
                    i, j = abs(i-goal_i), abs(j-goal_j)
                    estimate = i+(diagonal-1)*j if i > j else j+(diagonal-1)*i
                    heapq.heappush(queue, (spent+length+estimate, near))
        budget[0] -= len(closed)
        if target not in closed:
            return None
        route = [target]
        while route[-1] != first:
            route.append(parent[route[-1]])
        return [(node//width-1, node % width-1) for node in reversed(route)]

    def route(self, start, goal, budget):
        """Waypoints from start to goal at this clearance, or None when the grid has no way."""
        if self.clear(start, goal, self.clearance):
            return [start, goal]
        cells = self.entry(start), self.entry(goal)
        cells = None if None in cells else self.search(*cells, budget)
        if cells is None:
            return None
        points = [start, *map(self.center, cells), goal]
        # Pull the string taut: go straight to the furthest point in a clear line, and on from there.
        path, index = [start], 0
        while index < len(points)-1:
            index = next(k for k in range(len(points)-1, index, -1)
                         if k == index+1 or self.clear(points[index], points[k], self.clearance))
            if points[index] != path[-1]:
                path.append(points[index])
        return path


# Reciprocal avoidance ------------------------------------------------------
# A constraint (nx, nz, c) admits every velocity v with v . n >= c, |n| = 1.

def _along(lines, index, speed, target, extreme):
    """Best velocity on the boundary of one constraint within the earlier ones."""
    nx, nz, c = lines[index]
    dx, dz = -nz, nx
    reach = speed*speed-c*c
    if reach < 0:
        return None
    high = math.sqrt(reach)
    low = -high
    for mx, mz, limit in lines[:index]:
        slope, gap = dx*mx+dz*mz, limit-c*(nx*mx+nz*mz)
        if abs(slope) <= _EPSILON:
            if gap > _EPSILON:
                return None
        elif slope > 0:
            low = max(low, gap/slope)
        else:
            high = min(high, gap/slope)
        if low > high:
            return None
    wanted = target[0]*dx+target[1]*dz
    t = (high if wanted > 0 else low) if extreme else min(max(wanted, low), high)
    return nx*c+dx*t, nz*c+dz*t


def _solve(lines, speed, target, extreme=False):
    """Velocity nearest the target (or furthest along it) and the first failed constraint."""
    length = math.hypot(*target)
    scale = speed/length if length and (extreme or length > speed) else 1.
    velocity = target[0]*scale, target[1]*scale
    for index, (nx, nz, c) in enumerate(lines):
        if velocity[0]*nx+velocity[1]*nz < c-_EPSILON:
            better = _along(lines, index, speed, target, extreme)
            if better is None:
                return velocity, index
            velocity = better
    return velocity, len(lines)


def _safest(lines, hard, begin, speed, velocity):
    """Minimize the worst violation of the reciprocal constraints; walls stay hard."""
    worst = 0.
    for index in range(max(begin, hard), len(lines)):
        nx, nz, c = lines[index]
        if c-velocity[0]*nx-velocity[1]*nz <= worst:
            continue
        projected = list(lines[:hard])
        for mx, mz, limit in lines[hard:index]:
            x, z = mx-nx, mz-nz
            length = math.hypot(x, z)
            if length > _EPSILON:
                projected.append((x/length, z/length, (limit-c)/length))
        better, failed = _solve(projected, speed, (nx, nz), extreme=True)
        if failed == len(projected):
            velocity = better
        worst = max(worst, c-velocity[0]*nx-velocity[1]*nz)
    return velocity


def _reciprocal(offset, relative, radius, horizon, dt):
    """The least change of relative velocity that avoids contact, as (normal, amount)."""
    px, pz = offset
    square = px*px+pz*pz
    window = horizon if square > radius*radius else dt
    wx, wz = relative[0]-px/window, relative[1]-pz/window
    along, length = wx*px+wz*pz, math.hypot(wx, wz)
    if square <= radius*radius or along < 0 and along*along > radius*radius*length*length:
        if length <= _EPSILON:
            distance = math.sqrt(square)
            return (-px/distance, -pz/distance), radius/window
        return (wx/length, wz/length), radius/window-length
    leg = math.sqrt(square-radius*radius)
    side = 1. if px*wz-pz*wx > 0 else -1.
    dx, dz = side*(px*leg-side*pz*radius)/square, side*(side*px*radius+pz*leg)/square
    return (-dz, dx), relative[0]*dz-relative[1]*dx


def _closest(a, b, c, d):
    """Least distance between two points moving a to b and c to d in the same time."""
    px, pz = c[0]-a[0], c[1]-a[1]
    vx, vz = d[0]-b[0]-px, d[1]-b[1]-pz
    square = vx*vx+vz*vz
    t = min(max(-(px*vx+pz*vz)/square, 0.), 1.) if square else 0.
    return math.hypot(px+t*vx, pz+t*vz)


class _Walker:
    def __init__(self, name, start, goal, radius, speed):
        self.id, self.start, self.goal, self.radius, self.speed = name, start, goal, radius, speed
        self.position, self.velocity = start, (0., 0.)
        self.seen = start               # the previous position, which had a clear line to the waypoint
        self.path, self.index = [start, goal], 1
        self.skin = .01*radius          # spare room kept while walking; absorbs rounding
        self.nearest, self.stalled = math.inf, 0.
        self.want, self.pace, self.remaining = (0., 0.), 0., 0.

    def time_left(self):
        return self.remaining/self.pace if self.pace else 0.

    def left(self, point):
        """Route length from a point to the goal."""
        return math.dist(point, self.path[self.index])+sum(map(math.dist, self.path[self.index:], self.path[self.index+1:]))

    def aim(self, boxes, grid, budget, dt):
        """Head for the furthest waypoint in a clear line, slowing down for the goal."""
        if self.position == self.goal:
            self.want, self.pace, self.remaining = (0., 0.), 0., 0.
            return

        def visible(k):
            return boxes.clearance(self.position, self.path[k]) >= self.radius-_EPSILON

        while self.index+1 < len(self.path) and visible(self.index+1):
            self.index += 1
        if self.position == self.path[self.index] or not visible(self.index):
            # Pushed out of sight of the route: find another, or step back the way it came.
            path = grid.route(self.position, self.goal, budget)
            self.path, self.index = path or [self.position, self.seen, *self.path[self.index:]], 1
        self.seen = self.position
        target, self.remaining = self.path[self.index], self.left(self.position)
        leg = math.dist(self.position, target)
        self.pace = min(self.speed, math.sqrt(2*self.speed/_STOP_SECONDS*self.remaining), leg/dt)
        scale = self.pace/leg
        self.want = (target[0]-self.position[0])*scale, (target[1]-self.position[1])*scale


def _simulate(walkers, boxes, area, grids, budget, dt, max_steps):
    """Advance every agent together, one straight checked step per frame.

    Returns the positions per frame and the least obstacle clearance. Everyone
    drifts to one side in a crowd, which turns symmetric deadlocks into a
    roundabout. When an agent stops gaining ground anyway, it leads for a while:
    the others give way to it in full instead of by half.
    """
    x0, z0, x1, z1 = area

    def to_wall(p):
        return min(p[0]-x0, x1-p[0], p[1]-z0, z1-p[1])
    # Goals may be closer to an obstacle or to each other than the spare room allows.
    spare = [max(0., min(w.skin, boxes.clearance(w.goal, w.goal)-w.radius, to_wall(w.goal)-w.radius)) for w in walkers]
    room = [[a.radius+b.radius+max(0., min(a.skin, b.skin, math.dist(a.goal, b.goal)-a.radius-b.radius))
             for b in walkers] for a in walkers]
    trail, tightest = [[w.position for w in walkers]], [boxes.clearance(w.start, w.start)-w.radius for w in walkers]
    leader, lead_ends = None, 0
    while any(w.position != w.goal for w in walkers):
        _require(len(trail) <= max_steps, 'The agents do not all reach their goals in time.', 'CROWD_UNRESOLVED',
                 observed={w.id: round(w.left(w.position), 3) for w in walkers if w.position != w.goal},
                 correction='Widen the space, use fewer agents, spread the goals or allow a longer max_duration_s.')
        for w in walkers:
            w.aim(boxes, grids[w.radius], budget, dt)
        if leader is not None and (len(trail) >= lead_ends or walkers[leader].position == walkers[leader].goal):
            leader = None
        if leader is None:
            longest = max(range(len(walkers)), key=lambda k: walkers[k].stalled)
            if walkers[longest].stalled >= _JAM_SECONDS:
                leader, lead_ends, walkers[longest].stalled = longest, len(trail)+math.ceil(_LEAD_SECONDS/dt), 0.
        position = np.array(trail[-1])
        offset = position[:, None]-np.clip(position[:, None], boxes.low, boxes.high)
        distance = np.hypot(offset[..., 0], offset[..., 1])
        velocities, near = [], []
        for i, w in enumerate(walkers):
            p, reach, margin = w.position, w.speed*dt, w.radius+spare[i]
            # A half-plane that touches a convex box keeps the whole straight step outside it.
            lines = [(nx, nz, -max(0., d-margin)/dt) for nx, nz, d in
                     ((1., 0., p[0]-x0), (-1., 0., x1-p[0]), (0., 1., p[1]-z0), (0., -1., z1-p[1])) if d-margin < reach]
            for k in np.flatnonzero(distance[i] < margin+reach).tolist():
                d = float(distance[i, k])
                lines.append((float(offset[i, k, 0])/d, float(offset[i, k, 1])/d, -max(0., d-margin)/dt))
            hard, crowd, others = len(lines), 0., []
            for j, o in enumerate(walkers):
                d = math.dist(p, o.position)
                if i != j and d-room[i][j] < (w.speed+o.speed)*_HORIZON_SECONDS:
                    others.append((d, j))
                    if j < i and d-room[i][j] <= (w.speed+o.speed)*dt:
                        near.append((i, j))
            for d, j in sorted(others):
                o = walkers[j]
                q = o.position[0]-p[0], o.position[1]-p[1]
                if i == leader:         # Walk into any room the others make, but never into them.
                    lines.append((-q[0]/d, -q[1]/d, -max(0., d-room[i][j])/dt))
                    continue
                # Nobody walks on past the goal, so look no further ahead than either walk lasts.
                horizon = min(_HORIZON_SECONDS, max(w.time_left(), o.time_left(), dt))
                other, share = (o.want, 1.) if j == leader else (o.velocity, .5)
                (nx, nz), amount = _reciprocal(q, (w.velocity[0]-other[0], w.velocity[1]-other[1]),
                                               room[i][j], horizon, dt)
                lines.append((nx, nz, w.velocity[0]*nx+w.velocity[1]*nz+share*amount))
                if w.want[0]*q[0]+w.want[1]*q[1] > 0:
                    crowd += math.exp(-((d-room[i][j])/(2*w.radius))**2)
            drift = _DRIFT_RAD*min(1., crowd)*min(1., w.remaining/(4*w.radius))
            cosine, sine = math.cos(drift), math.sin(drift)
            want = w.want[0]*cosine-w.want[1]*sine, w.want[0]*sine+w.want[1]*cosine
            velocity, failed = _solve(lines, w.speed, want)
            velocities.append(velocity if failed == len(lines) else _safest(lines, hard, failed, w.speed, velocity))
        steps = []
        for i, (w, v) in enumerate(zip(walkers, velocities)):
            # Whole micrometers, so rounding noise cannot grow from frame to frame.
            step = round(w.position[0]+v[0]*dt, 6), round(w.position[1]+v[1]*dt, 6)
            if math.dist(step, w.goal) <= 2e-6:
                step = w.goal
            clearance = boxes.clearance(w.position, step)
            if min(clearance, to_wall(step)) < w.radius-_EPSILON:
                step = w.position
            else:
                tightest[i] = min(tightest[i], clearance-w.radius)
            steps.append(step)
        # Standing still is always safe, so cancel steps until no pair comes too close.
        changed = True
        while changed:
            changed = False
            for i, j in near:
                a, b = walkers[i], walkers[j]
                if (steps[i], steps[j]) != (a.position, b.position) and _closest(
                        a.position, steps[i], b.position, steps[j]) < a.radius+b.radius-_EPSILON:
                    steps[i], steps[j], changed = a.position, b.position, True
        for i, (w, step) in enumerate(zip(walkers, steps)):
            # Only a new least distance to go counts as progress, so pacing to and fro does not.
            left = w.left(step)
            if left <= w.nearest-.15*w.pace*dt:
                w.nearest, w.stalled = left, max(0., w.stalled-dt)
            elif i != leader:
                w.stalled += dt
            w.velocity = (step[0]-w.position[0])/dt, (step[1]-w.position[1])/dt
            w.position = step
        trail.append(steps)
    return trail, min(tightest)


# Public planning and output ------------------------------------------------

def _facing(points, speed, dt, max_turn):
    """Yaw per frame about +Y: the walking direction, turned no faster than allowed."""
    wanted = [math.atan2(b[0]-a[0], b[1]-a[1]) if math.dist(a, b) > .1*speed*dt else None
              for a, b in zip(points, points[1:])]
    yaw = next((angle for angle in wanted if angle is not None), 0.)
    result = [yaw]
    for angle in wanted:
        if angle is not None:
            # The remainder is the shorter way round, so yaw never jumps by a full turn.
            yaw += min(max(math.remainder(angle-yaw, math.tau), -max_turn), max_turn)
        result.append(yaw)
    return result


def _least_separation(trail):
    """Least center distance of any pair during any straight step."""
    points = np.array(trail)
    result = math.inf
    for offset in range(1, points.shape[1]):
        gap = points[:, offset:]-points[:, :-offset]
        move = np.diff(gap, axis=0)
        square = (move**2).sum(axis=2)
        t = np.clip(-(gap[:-1]*move).sum(axis=2)/np.where(square, square, 1), 0, 1)[..., None]
        result = min(result, float(np.hypot(*gap[0].T).min()),
                     float(np.linalg.norm(gap[:-1]+t*move, axis=2).min(initial=math.inf)))
    return result


def plan_crowd(agents, obstacles=(), *, fps, bounds_m=None, cell_m=None, agent_height_m=2., step_height_m=.02,
               max_turn_rad_s=math.tau, max_duration_s=120.):
    """Walk every agent from its start to its goal without contact.

    Each agent has exactly `id`, `start_m`, `goal_m`, `agent_radius_m` and
    `max_speed_mps`. All starts and goals share one Y, the floor. An obstacle is
    `{id, minimum, maximum}` in world meters; one that lies within `step_height_m`
    of the floor or above `agent_height_m` does not block. `bounds_m` is an
    optional [min_x, min_z, max_x, max_z] nobody's radius may leave. `cell_m` is
    the grid spacing, by default half of each agent's radius.

    Returns one sample per frame for every agent plus the terminal boundary, and
    raises `RigError` rather than return a plan that leaves an agent short of its goal.
    """
    fps = rate(fps)
    _require(10 <= fps <= 120, 'fps must be in [10,120].')
    dt = float(1/fps)
    turn = _number(max_turn_rad_s, 'max_turn_rad_s', .01, 1000)*dt
    steps = min(MAX_FRAMES, math.floor(_number(max_duration_s, 'max_duration_s', .1, 1000)*fps))
    height = _number(agent_height_m, 'agent_height_m', .01, 1000)
    low_step = _number(step_height_m, 'step_height_m', 0, 1000)
    _require(low_step < height, 'step_height_m must be below agent_height_m.')
    _require(isinstance(agents, (list, tuple)) and 1 <= len(agents) <= MAX_AGENTS, f'agents needs 1..{MAX_AGENTS} entries.')
    walkers, floors, seen = [], set(), set()
    for item in agents:
        _require(isinstance(item, dict) and set(item) == _AGENT_KEYS, 'Each agent needs exactly '+', '.join(sorted(_AGENT_KEYS))+'.')
        name = _identifier(item['id'], 'agents', seen)
        start, goal = _point(item['start_m'], 'start_m'), _point(item['goal_m'], 'goal_m')
        floors.update((start[1], goal[1]))
        speed = _number(item['max_speed_mps'], 'max_speed_mps', .01, 100)
        # Rounding a step to whole micrometers must not push it over the limit.
        walkers.append(_Walker(name, start[::2], goal[::2], _number(item['agent_radius_m'], 'agent_radius_m', .01, 100),
                               speed-1e-6/dt))
    _require(len(floors) == 1, 'Every start and goal must have the same Y: the planner walks one flat floor.', 'CROWD_FLOOR')
    floor = floors.pop()
    rows = _blocking_rows(obstacles, floor+low_step, floor+height)
    if bounds_m is None:
        # Room for everyone to walk around the outermost obstacle.
        pad = 8*max(w.radius for w in walkers)
        points = [p for w in walkers for p in (w.start, w.goal)]+[p for row in rows for p in (row[:2], row[2:])]
        area = (min(x for x, _ in points)-pad, min(z for _, z in points)-pad,
                max(x for x, _ in points)+pad, max(z for _, z in points)+pad)
    else:
        _require(isinstance(bounds_m, (list, tuple)) and len(bounds_m) == 4, 'bounds_m must be [min_x,min_z,max_x,max_z].')
        area = tuple(_number(x, 'bounds_m', -MAX_COORDINATE_M, MAX_COORDINATE_M) for x in bounds_m)
        _require(area[0] < area[2] and area[1] < area[3], 'bounds_m is empty or inverted.')
        rows = [row for row in rows if row[0] < area[2] and row[2] > area[0] and row[1] < area[3] and row[3] > area[1]]
    _require(len(rows) <= MAX_BLOCKING, 'Too many obstacles stand in the walking area.', 'CROWD_LIMIT',
             expected=MAX_BLOCKING, observed=len(rows), correction='Set bounds_m around the part of the scene that matters.')
    boxes = _Boxes(rows)
    for which in ('start', 'goal'):
        for index, w in enumerate(walkers):
            p = getattr(w, which)
            _require(boxes.clearance(p, p) >= w.radius-_EPSILON
                     and min(p[0]-area[0], area[2]-p[0], p[1]-area[1], area[3]-p[1]) >= w.radius-_EPSILON,
                     f'The {which} is closer than agent_radius_m to an obstacle or to bounds_m.', 'CROWD_BLOCKED', asset=w.id)
            for o in walkers[:index]:
                _require(math.dist(p, getattr(o, which)) >= w.radius+o.radius-_EPSILON,
                         f'Two {which} positions overlap.', 'CROWD_OVERLAP', asset=w.id, observed=o.id)
    if cell_m is not None:
        cell_m = _number(cell_m, 'cell_m', .001, 1000)
    grids = {w.radius: _Grid(boxes, area, cell_m or w.radius/2, w.radius) for w in walkers}
    budget = [MAX_SEARCH_CELLS]
    for w in walkers:
        w.path = grids[w.radius].route(w.start, w.goal, budget)
        _require(w.path is not None, 'No route keeps the agent clear of the obstacles.', 'CROWD_NO_ROUTE', asset=w.id,
                 correction='Move the goal or an obstacle, enlarge bounds_m, or use a smaller cell_m for a narrow gap.')
    routes = [w.path for w in walkers]
    trail, tightest = _simulate(walkers, boxes, area, grids, budget, dt, steps)

    def world(p):
        return [p[0], floor, p[1]]
    result = []
    for index, w in enumerate(walkers):
        points = [frame[index] for frame in trail]
        arrival = next((k+1 for k in range(len(points)-1, -1, -1) if points[k] != w.goal), 0)
        result.append(dict(id=w.id, arrival_frame=arrival, route_m=[world(p) for p in routes[index]], samples=[
            dict(time=dict(frame=frame, subframe_ticks=0),
                 transform=dict(translation=world(p), rotation=[0., math.sin(yaw/2), 0., math.cos(yaw/2)], scale=[1, 1, 1]))
            for frame, (p, yaw) in enumerate(zip(points, _facing(points, w.speed, dt, turn)))]))
    return dict(schema_version=1, fps=dict(numerator=fps.numerator, denominator=fps.denominator),
                duration_frames=len(trail)-1,
                # Null when there was nothing to keep clear of.
                minimum_separation_m=_least_separation(trail) if len(walkers) > 1 else None,
                minimum_obstacle_clearance_m=tightest if rows else None, agents=result)


def _agent(plan, agent_id):
    match = [item for item in plan['agents'] if item['id'] == agent_id]
    _require(len(match) == 1, 'The plan has no such agent.', asset=str(agent_id))
    return match[0]['samples']


def animation_tracks(plan, agent_id, node_id):
    """One agent as admitted world-space Animation3D node translation and rotation tracks."""
    samples = _agent(plan, agent_id)
    tracks = []
    for name, value_type, mode in (('translation', 'vec3', 'linear'), ('rotation', 'quaternion', 'quaternion-slerp')):
        track = dict(id='crowd-'+name, target=dict(kind='node', node_id=node_id, property=name), value_type=value_type,
                     coordinate_space='world', default_value=samples[0]['transform'][name],
                     keys=[dict(time=dict(item['time']), value=list(item['transform'][name]), interpolation=mode) for item in samples],
                     extrapolation_before='hold', extrapolation_after='hold', enabled=True)
        validate_contract(dict(schema_version=1, kind=KINDS['track'], value=track))
        tracks.append(track)
    return tracks


def rig_root_clip(rig, plan, agent_id, clip_id):
    """One agent as a validated rig clip that moves only the root bone, for layering under a walk."""
    from rig_animation import clip_from_poses
    from rig_math import qmatrix, qmul
    samples, fps = _agent(plan, agent_id), rate(plan['fps'])
    _require(fps.denominator == 1, 'Rig clips need a whole-number frame rate.')
    _require(len(samples) > 1, 'The agent never moves, so there is no clip to write.')
    root = rig.skeleton['root']
    rest = next(bone['rest'] for bone in rig.skeleton['bones'] if bone['id'] == root)
    poses = [dict(bones={root: dict(
        # Turn about the rig origin on the floor, not about the hip.
        translation=(np.array(item['transform']['translation'])+qmatrix(item['transform']['rotation'])[:3, :3] @ rest['translation']).tolist(),
        rotation=qmul(item['transform']['rotation'], rest['rotation']).tolist())}) for item in samples]
    return clip_from_poses(rig, clip_id, [float(item['time']['frame']/fps) for item in samples], poses, fps=int(fps))
