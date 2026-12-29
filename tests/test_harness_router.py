"""Offline waypoint routing contracts; coordinates and dimensions share one unit."""
import pathlib
import sys
import unittest
from fractions import Fraction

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

    def test_grid_path_cost_can_exceed_float_range(self):
        start, end = (0, 0, 0), (1e308, 1e308, 0)
        path = route_waypoints(start, end, bounds=(start, end),
                               grid_spacing=1e308, wire_diameter=0)
        self.assertIn(path, ([start, (1e308, 0, 0), end],
                             [start, (0, 1e308, 0), end]))

    def test_off_grid_connector_norm_can_exceed_float_range(self):
        origin, corner = (0, 0, 0), (1.1e308,) * 3
        for start, end in ((origin, corner), (corner, origin)):
            with self.subTest(start=start):
                path = route_waypoints(start, end, bounds=(origin, corner),
                                       grid_spacing=1.2e308, wire_diameter=0)
                self.assertEqual(path, [start, end])

    def test_opposite_extremes_fit_three_nodes(self):
        low, high = (-1e308, 0, 0), (1e308, 0, 0)
        for start, end in ((low, high), (high, low)):
            with self.subTest(start=start):
                path = route_waypoints(start, end, bounds=(low, high),
                                       grid_spacing=1e308, wire_diameter=0, max_nodes=3)
                self.assertEqual(path, [start, end])
        with self.assertRaisesRegex(RouteError, 'node limit'):
            route_waypoints(low, high, bounds=(low, high),
                            grid_spacing=1e308, wire_diameter=0, max_nodes=2)

    def test_large_grid_offset_does_not_snap_to_upper_bound(self):
        start, end = (1e308, 0, 0), (1e308, 1e308, 0)
        path = route_waypoints(start, end, grid_spacing=1e308, wire_diameter=0,
                               bounds=((-1e308, 0, 0), (1.5e308, 1e308, 0)),
                               max_nodes=6)
        self.assertEqual(path, [start, end])

    def test_decimal_grid_positions_stay_within_bounds(self):
        low, high = (-.2, 0, 0), (.1, .4, 0)
        path = route_waypoints((.1, 0, 0), (.1, .4, 0), bounds=(low, high),
                               grid_spacing=.1, wire_diameter=0)
        for point in path:
            for x, lo, hi in zip(point, low, high):
                self.assertLessEqual(lo, x)
                self.assertLessEqual(x, hi)

    def test_underflowing_bend_does_not_cross_obstacle(self):
        s, d = 1e-150, 1e-200
        path = route_waypoints((-s / 2, d, 0), (s, 0, 0),
                               bounds=((-s, 0, 0), (s, d, 0)),
                               grid_spacing=s, wire_diameter=0,
                               obstacles=[((0, d / 2, 0), (0, .8 * d, 0))])
        self.assertIn((0, 0, 0), path)
        for a, b in zip(path, path[1:]):
            if a[0] <= 0 <= b[0] and a[0] != b[0]:
                t = -Fraction(a[0]) / (Fraction(b[0]) - Fraction(a[0]))
                y = Fraction(a[1]) + t * (Fraction(b[1]) - Fraction(a[1]))
                self.assertFalse(Fraction(d / 2) <= y <= Fraction(.8 * d))

    def test_inflation_preserves_diagonal_approach_clearance(self):
        r = 2**-54
        start, end = (1, -2*r, 0), (1+4*r, 6*r, 0)
        with self.assertRaises(RouteError):
            route_waypoints(start, end, bounds=(start, end), grid_spacing=1,
                            wire_diameter=2*r, obstacles=[((1, 0, 0), (1, 0, 0))])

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
