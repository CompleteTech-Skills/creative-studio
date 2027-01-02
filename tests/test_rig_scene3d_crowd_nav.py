import heapq
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_crowd_nav import _clear, route, simulate


def box(x0, z0, x1, z1):
    return {'minimum': [x0, 0, z0], 'maximum': [x1, 2, z1]}


def intersects(a, b, rect):
    # Exact arithmetic keeps tangencies from rounding into gaps.
    low, high = Fraction(0), Fraction(1)
    for p, q, lo, hi in zip(a, b, rect[:2], rect[2:]):
        p, q, lo, hi = map(Fraction, (p, q, lo, hi))
        d = q - p
        if d == 0:
            if not lo <= p <= hi:
                return False
        else:
            t, u = sorted(((lo-p)/d, (hi-p)/d))
            low, high = max(low, t), min(high, u)
            if low > high:
                return False
    return True


def reference(blocked, size, start, goal):
    distances = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, p = heapq.heappop(queue)
        if cost != distances[p]:
            continue
        if p == goal:
            return cost
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                q = (p[0]+dx, p[1]+dz)
                if not (dx or dz) or not all(0 <= n < size for n in q) or q in blocked:
                    continue
                if dx and dz and ((p[0]+dx, p[1]) in blocked or (p[0], p[1]+dz) in blocked):
                    continue
                candidate = cost + math.hypot(dx, dz)
                if candidate < distances.get(q, math.inf):
                    distances[q] = candidate
                    heapq.heappush(queue, (candidate, q))
    return math.inf


def point_segment_distance(p, a, b):
    dx, dz = b[0]-a[0], b[1]-a[1]
    length2 = dx*dx + dz*dz
    t = 0 if not length2 else max(0, min(1, ((p[0]-a[0])*dx + (p[1]-a[1])*dz) / length2))
    return math.dist(p, (a[0]+t*dx, a[1]+t*dz))


def segment_distance(a, b, c, d):
    orient = lambda p, q, r: (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    crosses = (orient(a, b, c)*orient(a, b, d) <= 0
               and orient(c, d, a)*orient(c, d, b) <= 0
               and max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
               and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1])))
    if crosses:
        return 0.0
    return min(point_segment_distance(a, c, d), point_segment_distance(b, c, d),
               point_segment_distance(c, a, b), point_segment_distance(d, a, b))


class NavigationTests(unittest.TestCase):
    def _assert_crowd_safe(self, result, actor_specs, walls, dt):
        self.assertEqual(result.status, 'ok', result.reason)
        by_id = {actor.actor_id: actor for actor in result.actors}
        specs = {actor['id']: actor for actor in actor_specs}
        self.assertEqual(set(by_id), set(specs))
        for actor_id, trajectory in by_id.items():
            spec = specs[actor_id]
            self.assertEqual(trajectory.positions[0], tuple(spec['start']))
            self.assertEqual(trajectory.positions[-1], tuple(spec['goal']))
            self.assertEqual(len(trajectory.times), len(trajectory.positions))
            self.assertTrue(all(b > a for a, b in zip(trajectory.times, trajectory.times[1:])))
            for a, b, ta, tb in zip(trajectory.positions, trajectory.positions[1:],
                                    trajectory.times, trajectory.times[1:]):
                self.assertLessEqual(math.dist(a, b), spec['max_speed'] * (tb-ta) + 1e-9)
                for wall in walls:
                    lo, hi = wall['minimum'], wall['maximum']
                    rect = (lo[0]-spec['radius'], lo[2]-spec['radius'],
                            hi[0]+spec['radius'], hi[2]+spec['radius'])
                    self.assertFalse(intersects(a, b, rect), (actor_id, a, b, rect))
        ids = sorted(by_id)
        for i, aid in enumerate(ids):
            for bid in ids[i+1:]:
                one, two = by_id[aid], by_id[bid]
                self.assertEqual(one.times, two.times)
                for a, b, c, d in zip(one.positions, one.positions[1:],
                                      two.positions, two.positions[1:]):
                    self.assertGreaterEqual(segment_distance(a, b, c, d),
                                            specs[aid]['radius'] + specs[bid]['radius'] - 1e-8)

    def test_simultaneous_corner_swap_avoids_central_box_and_each_other(self):
        walls = [box(4, 4, 6, 6)]
        actors = [
            {'id': 'west', 'start': (1, 1), 'goal': (9, 9), 'radius': .25, 'max_speed': 1.5},
            {'id': 'east', 'start': (9, 1), 'goal': (1, 9), 'radius': .25, 'max_speed': 1.5},
        ]
        args = (actors, (0, 0, 10, 10), walls)
        result = simulate(*args, dt=.1, max_steps=300, cell_size=.5)
        self._assert_crowd_safe(result, actors, walls, .1)
        self.assertEqual(result, simulate(list(reversed(actors)), (0, 0, 10, 10), walls,
                                          dt=.1, max_steps=300, cell_size=.5))

    def test_different_speed_crossing_checks_between_sample_collisions(self):
        actors = [
            {'id': 'horizontal', 'start': (1, 5), 'goal': (9, 5), 'radius': .3, 'max_speed': 1.2},
            {'id': 'vertical', 'start': (5, 1), 'goal': (5, 9), 'radius': .3, 'max_speed': .7},
        ]
        result = simulate(actors, (0, 0, 10, 10), [], dt=.1, max_steps=250, cell_size=.5)
        self._assert_crowd_safe(result, actors, [], .1)
        self.assertEqual(result, simulate(actors, (0, 0, 10, 10), [], dt=.1,
                                          max_steps=250, cell_size=.5))

    def test_simulation_reports_start_goal_and_budget_failures(self):
        blocked_start = [{'id': 'a', 'start': (1, 1), 'goal': (8, 8), 'radius': .2,
                          'max_speed': 1}]
        self.assertEqual(simulate(blocked_start, (0, 0, 10, 10), [box(.5, .5, 1.5, 1.5)],
                                  dt=.1, max_steps=20).status, 'infeasible-start')
        wall = [box(4.9, 0, 5.1, 10)]
        self.assertEqual(simulate(blocked_start, (0, 0, 10, 10), wall,
                                  dt=.1, max_steps=200).status, 'no-route')
        slow = [{'id': 'a', 'start': (1, 1), 'goal': (8, 8), 'radius': .2,
                 'max_speed': .1}]
        self.assertEqual(simulate(slow, (0, 0, 10, 10), [], dt=.1, max_steps=2).status,
                         'step-budget')

    def test_off_grid_connectors_cannot_cross_blocked_corner(self):
        walls = [box(.9, -.1, 1.1, .1), box(-.1, .9, .1, 1.1)]
        for start, goal in (((.25, .25), (1, 1)), ((1, 1), (.25, .25))):
            with self.subTest(start=start):
                self.assertEqual(route(start, goal, (0, 0, 1, 1), walls).status, 'no-route')

    def test_mixed_decimal_corner_connectors_and_smoothing(self):
        a, b = (.15, .05), (.30000000000000004, .2)
        walls = [box(.29, 0, .31, .01), box(.1, .19, .11, .2)]
        for start, goal in ((a, b), (b, a)):
            with self.subTest(start=start):
                result = route(start, goal, (.1, 0, .31, .2), walls, cell_size=.2)
                self.assertEqual(result.status, 'no-route')
                detour = route(start, goal, (.1, 0, .31, .2), walls[:1], cell_size=.2)
                self.assertEqual(detour.path, (start, (.1, .2), goal))

    def test_exact_grid_edge_stays_clear_of_wall(self):
        # Index 3 is exactly .1. Rounding 3 * .1 first moves it onto the wall.
        face = .10000000000000003
        for a, bounds, wall in (
                ((.1, 0), (-.2, 0, .2, .1), box(face, 0, .2, .1)),
                ((0, .1), (0, -.2, .1, .2), box(0, face, .1, .2))):
            b = (.1, .1)
            for start, goal in ((a, b), (b, a)):
                with self.subTest(start=start, goal=goal):
                    result = route(start, goal, bounds, [wall], cell_size=.1)
                    self.assertEqual(result.status, 'ok')
                    self.assertEqual(result.path, (start, goal))
                    self.assertEqual(result.grid_cost, .1)

    def test_exact_boundary_row_allows_detour(self):
        a, b = (0, .6), (.7, .6)
        walls = [box(.3, .6, .4, 1.5)]
        for start, goal in ((a, b), (b, a)):
            with self.subTest(start=start):
                result = route(start, goal, (0, .6, .7, 1.65), walls, cell_size=.35)
                self.assertEqual(result.status, 'ok')
                self.assertEqual(max(z for x, z in result.path), 1.65)
                self.assert_safe(result.path, walls, 0)

    def test_exact_boundary_row_counts_toward_budget(self):
        # Four rows of 62,501 nodes exceed the budget.
        with self.assertRaisesRegex(ValueError, 'budget'):
            route((0, .6), (0, .6), (0, .6, 21875, 1.65), [], cell_size=.35)

    def test_partial_final_cell_keeps_in_bounds_connector(self):
        # .9 / .1 rounds up to 9, but the exact ratio is just below it.
        # Counting a tenth column would put 25,001 rows over budget.
        result = route((.8, 0), (.9, 0), (0, 0, .9, 2500.05), [], cell_size=.1)
        self.assertEqual(result.path, ((.8, 0), (.9, 0)))

    def test_decimal_grid_smoothing_preserves_blocked_corner(self):
        a, b = (.1, 0), (.30000000000000004, .2)
        walls = [box(.29, 0, .31, .01)]
        for start, goal in ((a, b), (b, a)):
            with self.subTest(start=start):
                result = route(start, goal, (.1, 0, .31, .2), walls, cell_size=.2)
                self.assertEqual(result.path, (start, (.1, .2), goal))

    def test_rounded_grid_boundary_cannot_escape_wall(self):
        walls = [box(.15, -.1, .25, .2)]
        for start, goal in (((0, 0), (.4, 0)), ((.4, 0), (0, 0))):
            with self.subTest(start=start):
                self.assertEqual(route(start, goal, (0, -.1, .4, .2), walls,
                                       cell_size=.1).status, 'no-route')

    def test_smoothing_respects_single_blocked_corner_in_both_directions(self):
        for start, goal, blocked, detour in (
                ((0, 0), (1, 1), (1, 0), (0, 1)),
                ((1, 1), (0, 0), (1, 0), (0, 1)),
                ((0, 1), (1, 0), (0, 0), (1, 1)),
                ((1, 0), (0, 1), (0, 0), (1, 1))):
            x, z = blocked
            walls = [box(x-.1, z-.1, x+.1, z+.1)]
            result = route(start, goal, (0, 0, 1, 1), walls)
            self.assertEqual(result.status, 'ok')
            self.assertEqual(result.path, (start, detour, goal))
            self.assertEqual(result.grid_cost, 2)

    def test_tangent_is_collision_and_route_detours(self):
        start, goal = (-1.9, -2), (.5, 2)
        walls = [box(.2, 1, .4, 1.5)]
        self.assertFalse(_clear(start, goal, ((.2, 1, .4, 1.5),)))
        for a, b in ((start, goal), (goal, start)):
            result = route(a, b, (-2, -2, 1, 2), walls)
            self.assertEqual(result.status, 'ok')
            self.assertGreater(len(result.path), 2)
            self.assert_safe(result.path, walls, 0)

    def test_inflated_corner_tangency_requires_detour(self):
        walls = [box(.4, 2, .6, 3)]
        # The exact inflated corner lies on x + z = 2.
        for start, goal in (((0, 2), (2, 0)), ((2, 0), (0, 2))):
            with self.subTest(start=start):
                result = route(start, goal, (0, 0, 2, 2), walls, clearance=.2)
                self.assertEqual(result.status, 'ok')
                self.assertGreater(result.grid_cost, 2 * math.sqrt(2))
                self.assertGreater(len(result.path), 2)
                self.assert_safe(result.path, walls, .2)

    def test_rounded_upper_face_leaves_parallel_gap(self):
        # The rounded sum is just above the exact inflated face.
        z = .1 + .2
        walls = [box(.5, 0, 1.5, .1)]
        for start, goal in (((1, z), (1, z)), ((0, z), (2, z))):
            with self.subTest(start=start):
                result = route(start, goal, (0, z, 2, z), walls, clearance=.2)
                self.assertEqual(result.status, 'ok')
                self.assertEqual(result.path, (start,) if start == goal else (start, goal))
                self.assert_safe(result.path, walls, .2)

    def test_thin_side_obstacles_allow_symmetric_diagonal(self):
        walls = [box(.4, 0, .6, .1), box(0, .4, .1, .6)]
        for start, goal in (((0, 0), (1, 1)), ((1, 1), (0, 0))):
            result = route(start, goal, (0, 0, 1, 1), walls)
            self.assertEqual(result.status, 'ok')
            self.assertEqual(result.path, (start, goal))
            self.assertAlmostEqual(result.grid_cost, math.sqrt(2))

    def test_small_grid_against_exhaustive_dijkstra(self):
        rng = random.Random(31)
        for _ in range(80):
            blocked = {(x, z) for x in range(5) for z in range(5)
                       if (x, z) not in ((0, 0), (4, 4)) and rng.random() < .24}
            walls = [box(x-.1, z-.1, x+.1, z+.1) for x, z in blocked]
            result = route((0, 0), (4, 4), (0, 0, 4, 4), walls, cell_size=1)
            expected = reference(blocked, 5, (0, 0), (4, 4))
            if math.isinf(expected):
                self.assertEqual(result.status, 'no-route')
            else:
                self.assertEqual(result.status, 'ok')
                self.assertAlmostEqual(result.grid_cost, expected)
                self.assert_safe(result.path, walls, 0)

    def assert_safe(self, path, walls, clearance):
        margin = Fraction(clearance)
        for a, b in zip(path, path[1:]):
            for wall in walls:
                lo, hi = wall['minimum'], wall['maximum']
                rect = (Fraction(lo[0]) - margin, Fraction(lo[2]) - margin,
                        Fraction(hi[0]) + margin, Fraction(hi[2]) + margin)
                self.assertFalse(intersects(a, b, rect))

    def test_doorway_and_exact_endpoints(self):
        walls = [box(2, 0, 3, 1.7), box(2, 3.3, 3, 5)]
        result = route((.2, 2.4), (4.8, 2.6), (0, 0, 5, 5), walls,
                       cell_size=.5, clearance=.2)
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result.path[0], (.2, 2.4))
        self.assertEqual(result.path[-1], (4.8, 2.6))
        self.assert_safe(result.path, walls, .2)

    def test_detours_are_deterministic_and_safe(self):
        walls = [box(2, 1.5, 3, 3.5)]
        args = ((0, 2.5), (5, 2.5), (0, 0, 5, 5), walls)
        result = route(*args, cell_size=.5, clearance=.1)
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result, route(*args, cell_size=.5, clearance=.1))
        self.assert_safe(result.path, walls, .1)

    def test_blocked_and_corner_cut(self):
        self.assertEqual(route((0, 0), (2, 2), (0, 0, 2, 2),
                               [box(1.9, 1.9, 2.1, 2.1)], cell_size=1).status, 'no-route')
        self.assertEqual(route((0, 0), (1, 1), (0, 0, 1, 1),
                               [box(.9, -.1, 1.1, .1), box(-.1, .9, .1, 1.1)],
                               cell_size=1).status, 'no-route')

    def test_thin_wall_crosses_grid_edges_and_smoothing(self):
        walls = [box(1.4, 0, 1.6, 3.2)]
        result = route((0, 1), (3, 1), (0, 0, 3, 4), walls, cell_size=1)
        self.assertEqual(result.status, 'ok')
        self.assertGreater(len(result.path), 2)
        self.assert_safe(result.path, walls, 0)
        self.assertEqual(route((0, 1), (3, 1), (0, 0, 3, 3), walls,
                               cell_size=1).status, 'no-route')

    def test_same_endpoint_and_blocked_start(self):
        result = route((.2, .3), (.2, .3), (0, 0, 1, 1), [], cell_size=.5)
        self.assertEqual(result.path, ((.2, .3),))
        self.assertEqual(result.grid_cost, 0)
        self.assertEqual(route((0, 0), (1, 1), (0, 0, 1, 1),
                               [box(0, 0, .1, .1)]).status, 'no-route')

    def test_integer_wall_face_cannot_round_away_from_tangent(self):
        n = 2**53
        walls = [box(n-2, 1, n+1, 1.25)]
        with self.assertRaisesRegex(ValueError, 'obstacle maximum'):
            route((n, 0), (n+2, 2), (n, 0, n+2, 2), walls, cell_size=2)

    def test_inexact_integer_endpoints_are_rejected(self):
        n = 2**53
        for a, b in ((n+1, n), (n, n+1)):
            with self.subTest(a=a), self.assertRaises(ValueError):
                route((a, 0), (b, 0), (n, 0, n+2, 0), [], cell_size=2)

    def test_overflowing_route_cost_is_not_no_route(self):
        # Diagonal, axial sum, and final off-grid connector respectively.
        for goal, step in (((1.3e308, 1.3e308), 1.3e308),
                           ((1e308, 0), 1e308), ((9e307, 0), 1e308)):
            start = (0, 0) if goal[1] else (-1e308, 0)
            with self.subTest(goal=goal), self.assertRaisesRegex(ValueError, 'cost'):
                route(start, goal, start + goal, [], cell_size=step)

    def test_overflowing_grid_offset_preserves_finite_node(self):
        # The second step has offset 2e308 but world coordinate 1e308.
        result = route((0, 0), (1e308, 0), (-1e308, 0, 1.5e308, 0),
                       [box(1.2e308, 0, 1.3e308, 0)], cell_size=1e308)
        self.assertEqual(result.grid_cost, 1e308)

    def test_validation_and_budget(self):
        with self.assertRaisesRegex(ValueError, "Inflated obstacle overflow"):
            route((0, 0), (1, 1), (0, 0, 1, 1), [box(0, 0, 1e308, 1)], clearance=1e308)
        for kwargs in ({'cell_size': 0}, {'cell_size': float('nan')},
                       {'cell_size': .000001}, {'clearance': -1}):
            with self.assertRaises(ValueError):
                route((0, 0), (1, 1), (0, 0, 1, 1), [], **kwargs)
        with self.assertRaises(ValueError):
            route((0, 0), (1, 1), (0, 0, 1, 1), [box(0, 0, float('inf'), 1)])


if __name__ == '__main__':
    unittest.main()
