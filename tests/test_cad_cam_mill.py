import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_cam_mill import plan_holding_tabs


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]


def horizontal_lengths(path):
    lengths = {}
    for a, b in zip(path, path[1:]):
        if a[2] == b[2]:
            lengths[a[2]] = lengths.get(a[2], 0) + math.dist(a[:2], b[:2])
        else:
            assert a[:2] == b[:2]
        assert a != b
    return lengths


class HoldingTabsTests(unittest.TestCase):
    def test_widths_corner_and_start_and_shallow_pass(self):
        shallow, final = plan_holding_tabs(SQUARE, [-1, -3], [0, 10, 25], 4, 1)
        self.assertEqual(shallow, [(x, y, -1) for x, y in SQUARE])
        self.assertEqual(final[0], final[-1])
        self.assertEqual(horizontal_lengths(final), {-2: 12, -3: 28})
        self.assertIn((10, 0, -2), final)
        self.assertIn((0, 0, -2), final)
        self.assertIn((2, 0, -2), final)
        self.assertIn((0, 2, -2), final)

    def test_reverse_traversal_and_boundaries_at_corners(self):
        reverse = list(reversed(SQUARE))
        final, = plan_holding_tabs(reverse, [-3], [8, 30], 4, 1)
        self.assertEqual(final[0], final[-1])
        self.assertEqual(horizontal_lengths(final), {-3: 32, -2: 8})
        self.assertEqual(final[1][:2], (0, 6))
        self.assertIn((0, 10, -2), final)
        self.assertIn((10, 10, -3), final)

    def test_reject_invalid_input(self):
        for contour, depths, centers, width, height in [
            ([(0, 0), (0, 0)], [-3], [1], 1, 1),
            (SQUARE[:-1], [-3], [1], 1, 1),
            (SQUARE, [-3], [1, 2], 4, 1),
            (SQUARE, [-3], [39, 1], 4, 1),
            (SQUARE, [-3], [0], 40, 1),
            (SQUARE, [-3], [0], 0, 1),
            (SQUARE, [-3], [0], 1, 3),
            (SQUARE, [-3], [0], 1, 0),
            (SQUARE, [-1, -3, -2], [0], 1, 1),
            (SQUARE, [-3], [float('nan')], 1, 1),
        ]:
            with self.subTest(contour=contour, depths=depths, centers=centers, width=width, height=height):
                with self.assertRaises(ValueError):
                    plan_holding_tabs(contour, depths, centers, width, height)

    def test_reject_inexact_integer_inputs(self):
        n = 2**53
        rectangle = [(0, 0), (2 * n, 0), (2 * n, 16), (0, 16), (0, 0)]
        shifted = [(x + n + 1, y) for x, y in SQUARE]
        for field, args in [
            # Rounding the center to n shifts both boundaries by 1 mm
            # while preserving the requested 4 mm width.
            ('center', (rectangle, [-3], [n + 1], 4, 1)),
            ('coordinate', (shifted, [-3], [4], 4, 1)),
            ('depth', (SQUARE, [-(n + 1)], [4], 4, 1)),
            ('width', (rectangle, [-3], [n], n + 1, 1)),
            ('height', (SQUARE, [-2 * n], [4], 4, n + 1)),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                plan_holding_tabs(*args)

        final, = plan_holding_tabs(rectangle, [-3], [n + 4], 4, 1)
        self.assertEqual([x for x, y, z in final if z == -2], [n + 2, n + 6])

    def test_single_tab_requires_full_depth_gap(self):
        rectangle = [(0, 0), (1.1, 0), (1.1, 2.2), (0, 2.2), (0, 0)]
        with self.assertRaises(ValueError):
            plan_holding_tabs(rectangle, [-3], [3.3], 6.6, 1)
        with self.assertRaises(ValueError):
            plan_holding_tabs(SQUARE, [-3], [0], 40 - 8 * math.ulp(40), 1)

    def test_reject_dimensions_lost_to_rounding(self):
        for centers, width, height in [
            ([5], 1e-16, 1),
            ([0], 1e-16, 1),
            ([1, 35], 1e-15, 1),
            ([5], 2, 1e-16),
        ]:
            with self.subTest(centers=centers, height=height), self.assertRaises(ValueError):
                plan_holding_tabs(SQUARE, [-3], centers, width, height)

    def test_narrow_tab_at_vertex_keeps_both_halves(self):
        corner = math.nextafter(10, math.inf)
        contour = [(0, 0), (corner, 0), (corner, 10), (0, 10), (0, 0)]
        width = 2 * math.ulp(corner)
        final, = plan_holding_tabs(contour, [-3], [corner], width, 1)
        self.assertEqual(horizontal_lengths(final)[-2], width)

    def test_reject_distorted_xy_transitions(self):
        shifted = [(x + 2**53, y) for x, y in SQUARE]
        # Rounding can collapse a tab or gap, stretch a tab, or shorten
        # the portion of a seam tab that lies along X.
        for centers, width in [([4], 1), ([2, 6], 3), ([3], 1), ([0], 2)]:
            with self.subTest(centers=centers), self.assertRaises(ValueError):
                plan_holding_tabs(shifted, [-3], centers, width, 1)

    def test_reject_equal_boundary_shifts(self):
        shifted = [(x + 2**53, y) for x, y in SQUARE]
        # Offsets 1 and 5 round to 0 and 4, preserving the width.
        with self.assertRaises(ValueError):
            plan_holding_tabs(shifted, [-3], [3], 4, 1)
        # Around the seam, the first edge gains what the last loses.
        both = [(x + 2**53, y + 2**53) for x, y in SQUARE]
        with self.assertRaises(ValueError):
            plan_holding_tabs(both, [-3], [1], 12, 1)
        for center in (0, 38):
            final, = plan_holding_tabs(both, [-3], [center], 8, 1)
            self.assertEqual(horizontal_lengths(final)[-2], 8)

    def test_reject_transverse_boundary_rounding(self):
        n = 2**43
        contour = [(n, 0), (n + 1 / 512, 200), (n + 10, 200), (n + 10, 0), (n, 0)]
        # Both boundaries round to X=n, preserving the measured width
        # while moving the raised segment off the first edge.
        for path in (contour, [(y, x) for x, y in contour]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                plan_holding_tabs(path, [-3], [50], 50, 1)

        # A translated diagonal with representable boundaries still works.
        exact = [(n, 0), (n + 120, 160), (n + 120, 0), (n, 0)]
        final, = plan_holding_tabs(exact, [-3], [50], 50, 1)
        self.assertIn((n + 15, 20, -2), final)
        self.assertIn((n + 45, 60, -2), final)

    def test_reject_shift_from_rounded_edge_start(self):
        n = 2**53
        contour = [(0, 0), (0, n), (3, n), (3, n + 10), (20, n + 10), (20, 0), (0, 0)]
        # The third edge starts at distance n + 3, which rounds to n + 4.
        with self.assertRaises(ValueError):
            plan_holding_tabs(contour, [-3], [n + 8], 4, 1)

    def test_reject_shift_from_rounded_edge_length(self):
        n = 2**53
        rectangle = [(-1, 0), (n, 0), (n, 16), (-1, 16), (-1, 0)]
        # The first edge measures n + 1. Rounding it to n puts the tab
        # at Y=6..10 instead of Y=5..9, with no change in width.
        with self.subTest(edge='horizontal'), self.assertRaises(ValueError):
            plan_holding_tabs(rectangle, [-3], [n + 8], 4, 1)
        # Both long edges lose 1 mm from the perimeter used for wrapping.
        with self.subTest(edge='seam'), self.assertRaises(ValueError):
            plan_holding_tabs(rectangle, [-3], [2 * n + 28], 16, 1)

        # The coordinate differences are exact but the hypotenuse rounds
        # down to n, losing almost a quarter millimeter.
        rise = 2**26
        diagonal = [(0, 0), (n, rise), (n, rise + 16), (0, 16), (0, 0)]
        with self.subTest(edge='diagonal'), self.assertRaises(ValueError):
            plan_holding_tabs(diagonal, [-3], [n + 8], 4, 1)
        with self.subTest(edge='inside diagonal'), self.assertRaises(ValueError):
            plan_holding_tabs(diagonal, [-3], [n // 2], 4, 1)

        # At center zero, the start is measured back from the seam.
        # Errors in the two long edges cancel out of that distance.
        final, = plan_holding_tabs(rectangle, [-3], [0], 8, 1)
        self.assertIn((-1, 4, -2), final)
        self.assertIn((3, 0, -2), final)

    def test_reject_compensating_width_errors(self):
        shifted = [(x + 2**53, y) for x, y in SQUARE]
        # The two runs measure 4 and 2, preserving only the total width.
        with self.assertRaises(ValueError):
            plan_holding_tabs(shifted, [-3], [2, 7], 3, 1)

    def test_reject_lost_contour_vertices(self):
        n = 2**53
        for contour in [
            [(0, 0), (n, 0), (n, 1), (0, 1), (0, 0)],
            [(0, 0), (n, 0), (0, 1), (0, 0)],
        ]:
            with self.subTest(contour=contour), self.assertRaises(ValueError):
                plan_holding_tabs(contour, [-3], [4], 4, 1)

    def test_touching_intervals_rejected(self):
        for centers, width in [([4, 8], 4), ([3.4, 5.4], 2), ([0.4, 38.4], 2)]:
            with self.subTest(centers=centers), self.assertRaises(ValueError):
                plan_holding_tabs(SQUARE, [-3], centers, width, 1)

    def test_separate_raised_runs_including_seam(self):
        final, = plan_holding_tabs(SQUARE, [-3], [0, 3.4, 6.1], 2, 1)
        runs = []
        length = 0
        for a, b in zip(final, final[1:]):
            if a[2] == b[2] == -2:
                length += math.dist(a[:2], b[:2])
            elif length:
                runs.append(length)
                length = 0
        if length:
            runs.append(length)
        # The first and last pieces are one run across the closed seam.
        runs[0] += runs.pop()
        self.assertEqual(len(runs), 3)
        for length in runs:
            self.assertAlmostEqual(length, 2)

    def test_previous_pass_must_preserve_tab_height(self):
        with self.assertRaises(ValueError):
            plan_holding_tabs(SQUARE, [-2.5, -3], [5], 2, 1)
        shallow, final = plan_holding_tabs(SQUARE, [-2, -3], [5], 2, 1)
        self.assertEqual(shallow, [(x, y, -2) for x, y in SQUARE])
        self.assertEqual(horizontal_lengths(final), {-3: 38, -2: 2})
        self.assertEqual(len(plan_holding_tabs(SQUARE, [-2.5, -3], [], 2, 1)), 2)

    def test_large_depth_preserves_requested_height(self):
        bottom = -(2**53)
        with self.assertRaises(ValueError):
            plan_holding_tabs(SQUARE, [bottom + 1, bottom], [5], 2, 3)
        with self.assertRaises(ValueError):
            plan_holding_tabs(SQUARE, [bottom], [5], 2, 1.5)
        shallow, final = plan_holding_tabs(SQUARE, [bottom + 3, bottom], [5], 2, 3)
        self.assertEqual(shallow[0][2], bottom + 3)
        self.assertEqual(horizontal_lengths(final)[bottom + 3], 2)

    def test_previous_pass_decimal_tab_top_rounding(self):
        shallow, final = plan_holding_tabs(SQUARE, [-0.2, -1.2], [5], 2, 1)
        self.assertEqual(shallow, [(x, y, -0.2) for x, y in SQUARE])
        self.assertAlmostEqual(horizontal_lengths(final)[-1.2 + 1], 2)
        shallow, final = plan_holding_tabs(SQUARE, [-0.8, -1.2], [5], 2, 0.4)
        self.assertEqual(shallow, [(x, y, -0.8) for x, y in SQUARE])
        self.assertAlmostEqual(horizontal_lengths(final)[-1.2 + 0.4], 2)
        with self.assertRaises(ValueError):
            plan_holding_tabs(SQUARE, [-0.201, -1.2], [5], 2, 1)

    def test_rounded_tab_path_must_remain_simple(self):
        u = math.ulp(1.0)
        # Both tab boundaries round to X=1. The raised segment then
        # retraces an edge, crosses an edge, or touches a distant vertex.
        for tail in [
            [(1, 9)],
            [(1 + u, 21.5), (1 - u / 2, 0.5)],  # Crosses X=1 at Y=7.5.
            [(0, 20), (1, 5), (0, 0)],
        ]:
            contour = [(1, 0), (1 + u, 20), *tail, (1, 0)]
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                plan_holding_tabs(contour, [-3], [5], 6, 1)

        # A slightly wider triangle keeps the rounded tab clear of the return.
        contour = [(1, 0), (1 + 6 * u, 20), (1, 9), (1, 0)]
        final, = plan_holding_tabs(contour, [-3], [5], 6, 1)
        self.assertEqual(horizontal_lengths(final)[-2], 6)

    def test_tabs_require_simple_contour(self):
        u = math.ulp(10.0)
        for contour in [
            [(0, 0), (10, 0), (0, 0)],
            [(0, 0), (10, 0), (5, 0), (5, 5), (0, 0)],
            [(0, 0), (10, 10), (0, 10), (10, 0), (0, 0)],
            [(0, 0), (10, 0), (10, 10), (5, 0), (0, 0)],
            [(0, 0), (10, 10), (10 + 3 * u, 10 + u), (0, 6), (0, 0)],
        ]:
            with self.subTest(contour=contour), self.assertRaises(ValueError):
                plan_holding_tabs(contour, [-3], [2], 1, 1)
        # Consecutive collinear edges continuing in the same direction are valid.
        contour = [(0, 0), (5, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
        self.assertEqual(horizontal_lengths(plan_holding_tabs(contour, [-3], [5], 2, 1)[0]),
                         {-3: 38, -2: 2})
        # A similarly close vertex on the other side does not cross.
        contour = [(0, 0), (10, 10), (10 + u, 10 + 3 * u), (0, 6), (0, 0)]
        self.assertEqual(len(plan_holding_tabs(contour, [-3], [2], 1, 1)), 1)


if __name__ == '__main__':
    unittest.main()
