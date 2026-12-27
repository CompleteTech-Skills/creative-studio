import math
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_kinematics_couplers import FourBarError, solve_four_bar


class FourBarTests(unittest.TestCase):
    def check_linkage(self, fixed_a, fixed_d, lengths, angle, branch):
        result = solve_four_bar(fixed_a, fixed_d, *lengths, angle, branch)
        b, c = result.input_pivot, result.output_pivot
        for p, q, length in ((fixed_a, b, lengths[0]), (b, c, lengths[1]),
                             (c, fixed_d, lengths[2])):
            self.assertAlmostEqual(math.dist(p, q) / length, 1.0, delta=2e-12)
        for p, q, theta in ((fixed_a, b, result.input_angle),
                            (b, c, result.coupler_angle),
                            (fixed_d, c, result.output_angle)):
            self.assertAlmostEqual(math.cos(theta), (q[0]-p[0])/math.dist(p, q), delta=2e-12)
            self.assertAlmostEqual(math.sin(theta), (q[1]-p[1])/math.dist(p, q), delta=2e-12)
        cross = ((fixed_d[0]-b[0])*(c[1]-b[1]) -
                 (fixed_d[1]-b[1])*(c[0]-b[0]))
        self.assertGreater(cross if branch == 'elbow_up' else -cross, 0)
        self.assertEqual(result, solve_four_bar(fixed_a, fixed_d, *lengths, angle, branch))
        return result

    def test_sweep_both_branches_and_translation(self):
        for offset, scale in (((0.0, 0.0), 1.0), ((12.0, -7.0), 1.0),
                              ((0.0, 0.0), 1e-12)):
            a = offset
            d = (offset[0] + 2*scale, offset[1])
            lengths = (scale, 2*scale, 2*scale)
            for i in range(72):
                for branch in ('elbow_up', 'elbow_down'):
                    with self.subTest(offset=offset, scale=scale, i=i, branch=branch):
                        self.check_linkage(a, d, lengths, i*math.tau/72, branch)

    def test_output_pivot_short_link_at_origin(self):
        # With centers one unit apart, the projection from the short
        # link's center toward the other center is half its squared length.
        for origin, lengths, expected_x in ((-1, (1, 1e-10, 1), 5e-21),
                                            (-2, (1, 1, 1e-10), -5e-21)):
            for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
                with self.subTest(origin=origin, branch=branch):
                    result = self.check_linkage((origin, 0), (origin + 2, 0),
                                                lengths, 0, branch)
                    x, y = result.output_pivot
                    self.assertAlmostEqual(x / expected_x, 1, delta=2e-12)
                    self.assertAlmostEqual(y / 1e-10, side, delta=2e-12)

    def test_output_pivot_displacement_overflow(self):
        # The displacement from the fixed input exceeds float range,
        # but the crank ends at zero and both intersections are finite.
        for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
            with self.subTest(branch=branch):
                result = solve_four_bar((-1e308, 0), (5e307, 0), 1e308,
                                        1e308, 5.5e307, 0, branch)
                x, y = result.output_pivot
                self.assertAlmostEqual(x / 1e308, 0.9475, delta=2e-12)
                self.assertAlmostEqual(y / 1e308, side * math.sqrt(1 - 0.9475**2),
                                       delta=2e-12)

    def test_close_centers_perpendicular_bisector(self):
        e = 2**-43
        for origin, gap in ((0, e), (-1, e + 2**-54)):
            b = origin + 1
            for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
                with self.subTest(origin=origin, branch=branch):
                    result = self.check_linkage((origin, 0), (b + gap, gap),
                                                (1, 3.5, 3.5), 0, branch)
                    offset = side * math.sqrt((3.5**2 - gap**2 / 2) / 2)
                    expected = (b + gap / 2 - offset, gap / 2 + offset)
                    self.assertLess(math.dist(result.output_pivot, expected), 2e-12)

    def test_extreme_input_angles(self):
        for theta in (-sys.float_info.max, math.ulp(0.0)):
            for branch in ('elbow_up', 'elbow_down'):
                with self.subTest(theta=theta, branch=branch):
                    result = self.check_linkage((0, 0), (2, 0), (1, 2, 2), theta, branch)
                    expected = (math.cos(theta), math.sin(theta))
                    self.assertLess(math.dist(result.input_pivot, expected), 2e-12)

    def test_nonzero_angle_close_centers(self):
        t, gap = 2**-27, 2**-43
        # Recover the small residuals without subtracting rounded cos or sin.
        dx = 2 * math.sin(t / 2)**2
        dy = gap + t**3 / 6  # omitted term is less than 2**-141
        distance = math.hypot(dx, dy)
        height = math.sqrt(1 - distance**2 / 4)
        for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
            with self.subTest(branch=branch):
                # At x=1 the returned crank pivot loses dx, rotating the gap.
                with self.assertRaisesRegex(ValueError, 'precision'):
                    solve_four_bar((0, 0), (1, t + gap), 1, 1, 1, t, branch)
                # Translating the pivot near zero makes the gap representable.
                result = self.check_linkage((-1, -t), (0, gap), (1, 1, 1), t, branch)
                expected = (-dx / 2 - side * height * dy / distance,
                            gap - dy / 2 + side * height * dx / distance)
                self.assertLess(math.dist(result.output_pivot, expected), 2e-12)

    def test_nonzero_angle_near_toggle(self):
        t, inset = 2**-27, 2**-44
        # The horizontal separation is 2 - loss. The vertical gap is
        # below 1e-24, negligible even at this toggle.
        loss = inset - 2 * math.sin(t / 2)**2
        height = math.sqrt(loss - loss**2 / 4)
        for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
            with self.subTest(branch=branch):
                result = self.check_linkage((0, 0), (3 - inset, t), (1, 1, 1), t, branch)
                self.assertAlmostEqual(result.output_pivot[1], t + side * height, delta=2e-12)

    def test_close_centers_unequal_radii(self):
        gap = 2**-43
        r, s = 3.5 + gap / 4, 3.5
        for branch in ('elbow_up', 'elbow_down'):
            with self.subTest(branch=branch):
                result = self.check_linkage((0, 0), (1 + gap, 0), (1, r, s), 0, branch)
                # The radius difference is exactly one quarter of the gap.
                self.assertAlmostEqual(result.output_pivot[0], 1 + gap / 2 + (r + s) / 8,
                                       delta=2e-12)

    def test_rounded_center_direction_loss(self):
        e = 2**-43
        for branch in ('elbow_up', 'elbow_down'):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, 'precision'):
                solve_four_bar((1, 0), (2 + e, e), 1 + 2**-52, 3.5, 3.5, 0, branch)

    def test_fixed_span_overflow(self):
        # The ground link spans twice the moving link length. The crank
        # ends at the origin and the other two links form an equilateral triangle.
        length = 1e308
        for ux, uy, angle in ((1, 0, 0), (0, 1, math.pi / 2)):
            a = (-length * ux, -length * uy)
            d = (length * ux, length * uy)
            for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
                with self.subTest(angle=angle, branch=branch):
                    result = solve_four_bar(a, d, length, length, length, angle, branch)
                    if angle == 0:
                        self.assertEqual(result.input_pivot, (0, 0))
                    else:
                        self.assertLess(math.hypot(*result.input_pivot) / length, 2e-12)
                    x, y = result.output_pivot
                    height = side * math.sqrt(3) / 2
                    self.assertAlmostEqual(x / length, ux / 2 - uy * height, delta=2e-12)
                    self.assertAlmostEqual(y / length, uy / 2 + ux * height, delta=2e-12)

    def test_center_separation_overflow(self):
        for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
            with self.subTest(branch=branch):
                result = solve_four_bar((0, 0), (1e308, 0), 1e308,
                                        1.5e308, 1.5e308, math.pi, branch)
                x, y = result.output_pivot
                self.assertAlmostEqual(x / 1e308, 0, delta=2e-12)
                self.assertAlmostEqual(y / 1e308, side * math.sqrt(1.25), delta=2e-12)

    def test_near_toggle_both_branches(self):
        for branch, side in (('elbow_up', 1), ('elbow_down', -1)):
            self.check_linkage((0, 0), (1-1e-9, 0), (1, 1, 1), math.pi, branch)
            for e, y in ((2**-44, 0), (2**-44 + 2**-51, 2**-23)):
                with self.subTest(branch=branch, y=y):
                    result = self.check_linkage((0, 0), (3-e, y), (1, 1, 1), 0, branch)
                    # Equal radii put the elbow on the perpendicular bisector.
                    height = math.sqrt(e - e*e/4 - y*y/4)
                    expected_y = y/2 + side * height * (2-e) / math.hypot(2-e, y)
                    self.assertAlmostEqual(result.output_pivot[1], expected_y, delta=2e-12)

            with self.subTest(branch=branch, toggle='inner'):
                e = 2**-44
                result = self.check_linkage((0, 0), (3+e, 0), (1, 3, 1), 0, branch)
                # The unit rocker projects along the center line by 1 - loss.
                loss = e * (6+e) / (2 * (2+e))
                height = math.sqrt(loss * (2-loss))
                self.assertAlmostEqual(result.output_pivot[1], side * height, delta=2e-12)

    def test_diagnostics(self):
        cases = [((0, 0), (3, 0), (1, 1, 1), math.pi, 'unreachable'),
                 ((-1e308, 0), (1e308, 0), (1e308, 4e307, 4e307), 0, 'unreachable'),
                 ((-1e308, 0), (1e308, 0), (1e308, 5e307, 5e307), 0, 'singular'),
                 ((0, 0), (3, 0), (1, 1, 1), 0, 'singular'),
                 ((0, 0), (2, 0), (1, 2, 1), 0, 'singular'),
                 ((0, 0), (1.5, 0), (1, 3, 1), 0, 'unreachable'),
                 ((0, 0), (1, 0), (1, 1, 1), 0, 'coincident_centers'),
                 ((0, 0), (1, 0), (1, 3, 1), 0, 'coincident_centers')]
        for a, d, lengths, angle, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(FourBarError) as caught:
                    solve_four_bar(a, d, *lengths, angle, 'elbow_up')
                self.assertEqual(caught.exception.code, code)
                self.assertNotIn('nan', str(caught.exception).lower())
                self.assertNotIn('inf', str(caught.exception).lower())

    def test_world_coordinate_precision_loss(self):
        offset = 2**53
        for branch in ('elbow_up', 'elbow_down'):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, 'precision'):
                solve_four_bar((offset, offset), (offset + 2, offset),
                               1, 1, 1, 0, branch)

    def test_subnormal_crank_ratio_precision_loss(self):
        scale = 1e308
        # The second crank retains its length but loses its small Y component.
        for crank, angle in ((5e-16, 0.4), (math.ulp(0.0) * scale, 1e-7)):
            for branch in ('elbow_up', 'elbow_down'):
                with self.subTest(crank=crank, angle=angle, branch=branch):
                    with self.assertRaisesRegex(ValueError, 'precision'):
                        solve_four_bar((0, 0), (scale, 0), crank, scale, scale, angle, branch)

    def test_unequal_radius_precision_loss(self):
        for branch in ('elbow_up', 'elbow_down'):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, 'precision'):
                solve_four_bar((0, 0), (1, 0), 0.25, 0.75, 1e-10, 0, branch)

    def test_import_with_delivery_runner_paths(self):
        root = Path(__file__).resolve().parents[1]
        code = ("import sys; sys.path[:0] = sys.argv[1:]; "
                "import test_rig_cad_four_bar")
        result = subprocess.run([sys.executable, '-I', '-c', code,
                                 str(root / 'scripts'), str(root / 'tests')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_inputs(self):
        for args in [((0, 0), (1, 0), 0, 1, 1, 0, 'elbow_up'),
                     ((0, 0), (1, 0), 1, 1, 1, math.nan, 'elbow_up'),
                     ((0, math.inf), (1, 0), 1, 1, 1, 0, 'elbow_up'),
                     ((0, 0), (1, 0), 1, 1, 1, 0, 'left')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                solve_four_bar(*args)


if __name__ == '__main__':
    unittest.main()
