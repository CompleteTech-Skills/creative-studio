"""Offline navigation and planted-foot slice of the crowd demonstration."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_procedural_gait import sample_gait
from scene3d_crowd_nav import route


LEGS = {'FL': (-.25, .3), 'FR': (.25, .3),
        'HL': (-.25, -.3), 'HR': (.25, -.3)}
PHASE = {'FL': 0., 'HR': 0., 'FR': .5, 'HL': .5}
CLEARANCE = .4  # Exceeds the length of every fixed world-space leg offset.
DURATION = 12.
WALLS = [
    {'minimum': [2., 0., .8], 'maximum': [3., 2., 2.2]},
    {'minimum': [4., 0., 4.8], 'maximum': [5., 2., 6.2]},
]
LANES = [((0., 1.5), (7., 1.5), (0., 0., 7., 3.)),
         ((0., 5.5), (7., 5.5), (0., 4., 7., 7.))]


def intersects_rectangle(a, b, rect):
    """Closed segment/rectangle intersection via endpoint and edge tests."""
    x0, z0, x1, z1 = rect
    def inside(p):
        return x0 <= p[0] <= x1 and z0 <= p[1] <= z1

    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def edge_hit(p, q):
        c1, c2 = cross(a, b, p), cross(a, b, q)
        c3, c4 = cross(p, q, a), cross(p, q, b)
        return (c1 * c2 <= 0 and c3 * c4 <= 0 and
                max(min(a[0], b[0]), min(p[0], q[0])) <= min(max(a[0], b[0]), max(p[0], q[0])) and
                max(min(a[1], b[1]), min(p[1], q[1])) <= min(max(a[1], b[1]), max(p[1], q[1])))

    corners = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    return inside(a) or inside(b) or any(edge_hit(p, q) for p, q in zip(corners, corners[1:] + corners[:1]))


class DistancePath:
    def __init__(self, points):
        self.points = points
        self.distances = [0.]
        for a, b in zip(points, points[1:]):
            self.distances.append(self.distances[-1] + math.dist(a, b))
        self.turn_times = [DURATION * d / self.distances[-1] for d in self.distances]

    def __call__(self, time):
        distance = min(max(time / DURATION, 0.), 1.) * self.distances[-1]
        for i, end in enumerate(self.distances[1:]):
            if distance <= end:
                fraction = (distance - self.distances[i]) / (end - self.distances[i])
                a, b = self.points[i:i+2]
                return tuple(x + fraction * (y - x) for x, y in zip(a, b))
        return self.points[-1]


class CrowdMotionAcceptance(unittest.TestCase):
    def test_routes_and_planted_feet(self):
        self.assertGreater(CLEARANCE, max(math.hypot(*offset) for offset in LEGS.values()))
        paths = []
        turn_in_stance = False
        for start, goal, bounds in LANES:
            result = route(start, goal, bounds, WALLS, cell_size=.5, clearance=CLEARANCE)
            self.assertEqual(result.status, 'ok')
            self.assertEqual(result, route(start, goal, bounds, WALLS, cell_size=.5, clearance=CLEARANCE))
            self.assertEqual((result.path[0], result.path[-1]), (start, goal))
            self.assertGreater(len(result.path), 2)
            self.assertGreater(sum(math.dist(a, b) for a, b in zip(result.path, result.path[1:])), math.dist(start, goal))
            for a, b in zip(result.path, result.path[1:]):
                for wall in WALLS:
                    lo, hi = wall['minimum'], wall['maximum']
                    rect = (lo[0]-CLEARANCE, lo[2]-CLEARANCE, hi[0]+CLEARANCE, hi[2]+CLEARANCE)
                    self.assertFalse(intersects_rectangle(a, b, rect), (a, b, rect))
            path = DistancePath(result.path)
            paths.append(path)
            self.assertEqual(path(-1), start)
            self.assertEqual(path(DURATION + 1), goal)
            for t, point in zip(path.turn_times, result.path):
                self.assertLess(math.dist(path(t), point), 1e-10)

            times = [i / 100 for i in range(1201)]
            args = dict(path=path, legs=LEGS, pattern='trot', times=times,
                        stride_duration=1., duty_factor=.6, swing_height=.2)
            gait = sample_gait(**args)
            self.assertEqual(gait, sample_gait(**args))
            for contact in gait['contacts']:
                leg = contact['leg']
                samples = [s for s in gait['samples'] if contact['start'] <= s['time'] < contact['end']]
                self.assertGreaterEqual(len(samples), 2, contact)
                for sample in samples:
                    t = sample['time']
                    touchdown = math.floor(t + PHASE[leg]) - PHASE[leg]
                    root = path(touchdown)
                    expected = (root[0] + LEGS[leg][0], 0., root[1] + LEGS[leg][1])
                    self.assertTrue(sample['stance'][leg])
                    self.assertEqual(sample['targets'][leg], expected)
                    self.assertEqual(sample['targets'][leg], contact['target'])
                for turn in path.turn_times[1:-1]:
                    if contact['start'] < turn < contact['end'] and any(s['time'] < turn for s in samples) and any(s['time'] > turn for s in samples):
                        turn_in_stance = True
            # Every planted sample must be represented by exactly one half-open contact.
            for sample in gait['samples'][:-1]:
                for leg, planted in sample['stance'].items():
                    contacts = [c for c in gait['contacts'] if c['leg'] == leg and c['start'] <= sample['time'] < c['end']]
                    self.assertEqual(len(contacts), int(planted))
        self.assertTrue(turn_in_stance)

        # Relative position is linear between route vertices, so minimize its
        # distance over each interval, including simultaneous turns and holds.
        breaks = sorted(set(paths[0].turn_times + paths[1].turn_times))
        for t0, t1 in zip(breaks, breaks[1:]):
            a0, b0 = paths[0](t0), paths[1](t0)
            a1, b1 = paths[0](t1), paths[1](t1)
            relative = (a0[0]-b0[0], a0[1]-b0[1])
            delta = ((a1[0]-b1[0])-relative[0], (a1[1]-b1[1])-relative[1])
            length2 = sum(v*v for v in delta)
            u = min(1., max(0., -sum(x*y for x, y in zip(relative, delta))/length2)) if length2 else 0.
            separation = math.hypot(*(x + u*y for x, y in zip(relative, delta)))
            self.assertGreater(separation, 2 * CLEARANCE)

    def test_blocked_lane(self):
        barrier = {'minimum': [3., 0., 0.], 'maximum': [4., 2., 3.]}
        start, goal, bounds = LANES[0]
        result = route(start, goal, bounds, [barrier], cell_size=.5, clearance=CLEARANCE)
        self.assertEqual(result.status, 'no-route')
        self.assertEqual(result.path, ())
        self.assertIsNone(result.grid_cost)
        self.assertEqual(result, route(start, goal, bounds, [barrier], cell_size=.5, clearance=CLEARANCE))


if __name__ == '__main__':
    unittest.main()
