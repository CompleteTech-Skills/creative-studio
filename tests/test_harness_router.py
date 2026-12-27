"""Offline waypoint routing contracts; coordinates and dimensions share one unit."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from harness_router import RouteError, route_waypoints


class WaypointTests(unittest.TestCase):
    def route(self, start, end, obstacles=(), anchors=(), bounds=((-2, -2, -2), (8, 4, 2)), **kw):
        return route_waypoints(start, end, anchors=anchors, obstacles=obstacles,
                               wire_diameter=kw.pop('wire_diameter', 0.2),
                               grid_spacing=1, bounds=bounds, **kw)

    def test_vertical_detour_and_repeatability(self):
        box = ((2, -2, -2), (4, 1, 2))
        args = ((0, 0, 0), (6, 0, 0))
        path = self.route(*args, obstacles=[box])
        self.assertEqual(path, self.route(*args, obstacles=[box]))
        self.assertEqual(path[0], args[0])
        self.assertEqual(path[-1], args[1])
        self.assertTrue(any(p[1] > 1.1 for p in path))
        # Every entire segment must avoid the inflated obstacle, not just nodes.
        for a, b in zip(path, path[1:]):
            for n in range(1001):
                t = n / 1000
                p = tuple(a[i] + t * (b[i] - a[i]) for i in range(3))
                self.assertFalse(all(box[0][i] - .1 <= p[i] <= box[1][i] + .1 for i in range(3)))

    def test_channel_blocked_by_wire_clearance(self):
        boxes = [((2, -2, -2), (4, -.05, 2)), ((2, .05, -2), (4, 2, 2))]
        with self.assertRaises(RouteError):
            self.route((0, 0, 0), (6, 0, 0), obstacles=boxes,
                       bounds=((-1, -1, -1), (7, 1, 1)))

    def test_obstructed_anchor_and_ordered_anchors(self):
        with self.assertRaises(RouteError):
            self.route((0, 0, 0), (6, 0, 0), anchors=[(3, 0, 0)],
                       obstacles=[((2, -1, -1), (4, 1, 1))])
        anchors = [(2, 0, 0), (4, 0, 0)]
        path = self.route((0, 0, 0), (6, 0, 0), anchors=anchors)
        self.assertLess(path.index(anchors[0]), path.index(anchors[1]))

    def test_connector_approach_cannot_cross_box(self):
        with self.assertRaises(RouteError):
            self.route((.4, .4, .4), (3, 0, 0),
                       obstacles=[((.5, -.5, -.5), (.6, 1, 1)),
                                  ((-.5, .5, -.5), (1, .6, 1)),
                                  ((-.5, -.5, .5), (1, 1, .6)),
                                  ((-.1, -.5, -.5), (0, 1, 1)),
                                  ((-.5, -.1, -.5), (1, 0, 1)),
                                  ((-.5, -.5, -.1), (1, 1, 0))],
                       wire_diameter=0.0)

    def test_corner_contact_on_only_approach_is_blocked(self):
        start, end = (.01, 1, 0), (-.02, -2, 0)
        with self.assertRaises(RouteError):
            route_waypoints(start, end, bounds=(end, start), grid_spacing=4,
                            wire_diameter=.2,
                            obstacles=[((-1, .1, -1), (-.1, 2, 1))])

    def test_decimal_grid_positions_stay_within_bounds(self):
        low, high = (-.2, 0, 0), (.1, .4, 0)
        path = route_waypoints((.1, 0, 0), (.1, .4, 0), bounds=(low, high),
                               grid_spacing=.1, wire_diameter=0)
        for point in path:
            for x, lo, hi in zip(point, low, high):
                self.assertLessEqual(lo, x)
                self.assertLessEqual(x, hi)

    def test_exhaustion_and_invalid_inputs(self):
        with self.assertRaises(RouteError):
            self.route((0, 0, 0), (6, 0, 0), max_nodes=1)
        for value in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                route_waypoints((0, 0, 0), (1, 0, 0), grid_spacing=value, wire_diameter=0)
        with self.assertRaises(RouteError):
            route_waypoints((0, 0, 0), (1e8, 0, 0), grid_spacing=1, wire_diameter=0)


if __name__ == '__main__':
    unittest.main()
