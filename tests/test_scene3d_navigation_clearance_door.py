"""Independent clearance checks for a centered Scene3D navigation doorway."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_crowd_nav import route


def wall(z0, z1):
    return {'minimum': [4, 0, z0], 'maximum': [5, 2, z1]}


def intersects_closed_segment(a, b, rectangle):
    """Exact slab test for a closed segment and closed axis-aligned rectangle."""
    low, high = Fraction(0), Fraction(1)
    for p, q, lo, hi in zip(a, b, rectangle[:2], rectangle[2:]):
        p, q, lo, hi = map(Fraction, (p, q, lo, hi))
        delta = q - p
        if delta == 0:
            if not lo <= p <= hi:
                return False
            continue
        first, last = sorted(((lo - p) / delta, (hi - p) / delta))
        low, high = max(low, first), min(high, last)
        if low > high:
            return False
    return True


class CenteredDoorClearanceTests(unittest.TestCase):
    bounds = (0, 0, 8, 8)
    start, goal = (1, 4), (7, 4)
    cell_size = 1

    def assert_segments_clear(self, path, obstacles, clearance):
        margin = Fraction(clearance)
        for a, b in zip(path, path[1:]):
            for obstacle in obstacles:
                lo, hi = obstacle['minimum'], obstacle['maximum']
                inflated = (Fraction(lo[0]) - margin, Fraction(lo[2]) - margin,
                            Fraction(hi[0]) + margin, Fraction(hi[2]) + margin)
                self.assertFalse(intersects_closed_segment(a, b, inflated),
                                 (a, b, inflated))

    def test_below_half_gap_clearance_is_safe_both_directions(self):
        obstacles = [wall(0, 3), wall(5, 8)]  # centered opening has width 2
        for start, goal in ((self.start, self.goal), (self.goal, self.start)):
            with self.subTest(start=start):
                result = route(start, goal, self.bounds, obstacles,
                               cell_size=self.cell_size, clearance=0.25)
                self.assertEqual(result.status, 'ok')
                self.assertEqual(result.path[0], start)
                self.assertEqual(result.path[-1], goal)
                self.assert_segments_clear(result.path, obstacles, Fraction(1, 4))

    def test_half_gap_clearance_blocks_with_no_path_or_cost_both_directions(self):
        obstacles = [wall(0, 3), wall(5, 8)]
        for start, goal in ((self.start, self.goal), (self.goal, self.start)):
            with self.subTest(start=start):
                result = route(start, goal, self.bounds, obstacles,
                               cell_size=self.cell_size, clearance=1)
                self.assertEqual(result.status, 'no-route')
                self.assertEqual(result.path, ())
                self.assertIsNone(result.grid_cost)

    def test_wider_opening_is_positive_control_at_half_clearance(self):
        obstacles = [wall(0, 2), wall(6, 8)]  # centered opening has width 4
        result = route(self.start, self.goal, self.bounds, obstacles,
                       cell_size=self.cell_size, clearance=1)
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result.path[0], self.start)
        self.assertEqual(result.path[-1], self.goal)
        self.assert_segments_clear(result.path, obstacles, 1)


if __name__ == '__main__':
    unittest.main()
