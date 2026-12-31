import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from puppet2d_ik import solve_two_link, solve_fabrik, solve_sequence


class PlanarIKTests(unittest.TestCase):
    def test_discovery_without_repository_root_on_path(self):
        root = Path(__file__).resolve().parents[1]
        code = ("import sys, unittest; "
                "sys.path[:] = [sys.argv[1], sys.argv[2]] + sys.path; "
                "suite = unittest.defaultTestLoader.discover(sys.argv[2], pattern='test_puppet2d_ik.py'); "
                "assert not unittest.defaultTestLoader.errors, unittest.defaultTestLoader.errors")
        subprocess.run([sys.executable, '-I', '-c', code, str(root / 'scripts'),
                        str(root / 'tests')], cwd=root / 'tests', check=True)

    def assert_pose(self, result, lengths, target, tolerance=1e-4):
        points = result.joints
        for a, b, length in zip(points, points[1:], lengths):
            self.assertAlmostEqual(math.dist(a, b), length, places=8)
        self.assertAlmostEqual(result.residual, math.dist(points[-1], target), places=9)
        self.assertLessEqual(result.residual, tolerance)

    def test_two_link_mirrors_and_reaches(self):
        for sign in (1, -1):
            result = solve_two_link([(0, 0), (2, 0), (4, 0)], (2, 1), bend_sign=sign)
            self.assert_pose(result, [2, 2], (2, 1))
            x, y = result.joints[1]
            self.assertGreater(sign * (2*y - x), 0)

    def test_two_link_root_and_unreachable(self):
        result = solve_two_link([(0, 0), (2, 0), (4, 0)], (0, 0))
        self.assert_pose(result, [2, 2], (0, 0))
        result = solve_two_link([(0, 0), (2, 0), (3, 0)], (0, 0))
        self.assertAlmostEqual(result.residual, 1)
        result = solve_two_link([(0, 0), (2, 0), (4, 0)], (10, 0))
        self.assertAlmostEqual(result.residual, 6)

    def test_two_link_root_target_normalizes_subnormal_seed_heading(self):
        for step in (math.ulp(0.0), 1e-320, -1e-320):
            with self.subTest(step=step):
                chain = [(0.0, 0.0), (step, step), (1.0, 0.0)]
                result = solve_two_link(chain, chain[0])
                self.assertEqual(result.joints[0], chain[0])
                self.assertEqual(result.joints[1], (-step, -step))
                self.assertTrue(math.isclose(result.residual, 1.0, rel_tol=1e-15))
                for start, end, a, b in zip(chain, chain[1:], result.joints, result.joints[1:]):
                    self.assertTrue(math.isclose(math.dist(start, end), math.dist(a, b),
                                                 rel_tol=1e-8))

    def test_two_link_clamps_when_target_displacement_overflows(self):
        for target in ((1e308, 0), (0, -1e308), (-1e308, 5e307),
                       (1e308, -1e308), (7e307, 7e307)):
            chain = ((-target[0], -target[1]), (-target[0]/2, -target[1]/2), (0, 0))
            for sign in (1, -1):
                with self.subTest(target=target, sign=sign):
                    result = solve_two_link(chain, target, bend_sign=sign)
                    length = math.dist(chain[0], chain[1])
                    for actual, expected in zip(result.joints, chain):
                        self.assertLessEqual(math.dist(actual, expected), length * 1e-14)
                    self.assertTrue(math.isclose(result.residual, math.hypot(*target), rel_tol=1e-14))

    def test_two_link_nearly_equal_folded_lengths(self):
        for chain in ([(0, 0), (100, 0), (200.0000000000001, 0)],
                      [(0, 0), (100.0000000000001, 0), (200.0000000000001, 0)]):
            lengths = [math.dist(a, b) for a, b in zip(chain, chain[1:])]
            for target in ((0, 0), (2e-13, 0)):
                with self.subTest(chain=chain, target=target):
                    result = solve_two_link(chain, target)
                    for a, b, length in zip(result.joints, result.joints[1:], lengths):
                        self.assertAlmostEqual(math.dist(a, b), length, places=10)

    def test_two_link_rotated_diagonal_fold(self):
        # The rounded diagonal lengths can differ by less than the true
        # inner radius, or even compare equal.
        for s in (2**-39, 2**-41, -2**-39):
            chain = [(0, 0), (4096, 4096), (-s, -s)]
            for sign in (1, -1):
                with self.subTest(s=s, sign=sign):
                    result = solve_two_link(chain, (s, s), bend_sign=sign)
                    self.assertEqual(result.joints, ((0, 0), (-4096, -4096), (s, s)))
                    self.assertEqual(result.residual, 0)

    def test_two_link_clamps_inside_diagonal_fold(self):
        for s in (2**-39, 2**-41, -2**-39):
            chain = [(0, 0), (4096, 4096), (-s, -s)]
            target = (0.75*s, 0.75*s)
            with self.subTest(s=s):
                result = solve_two_link(chain, target)
                x, y = result.joints[1]
                self.assertAlmostEqual(x, -4096)
                self.assertAlmostEqual(y, -4096)
                for coord in result.joints[-1]:
                    self.assertTrue(math.isclose(coord, s, rel_tol=1e-14))
                self.assertTrue(math.isclose(result.residual, math.dist(target, (s, s))))

    def test_two_link_asymmetric_lengths_keep_both_bends(self):
        for chain in ([(0, 0), (4096, 0), (4096, 0.00001)],
                      [(0, 0), (4096, 0), (4096, 1e-13)],
                      [(0, 0), (0, 1e-13), (4096, 1e-13)],
                      [(0, 0), (0.00001, 0), (4096.00001, 0)]):
            lengths = [math.dist(a, b) for a, b in zip(chain, chain[1:])]
            for sign in (1, -1):
                with self.subTest(chain=chain, sign=sign):
                    result = solve_two_link(chain, (4096, 0), bend_sign=sign)
                    for a, b, length in zip(result.joints, result.joints[1:], lengths):
                        self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
                    self.assertGreater(sign * result.joints[1][1], 0)
                    solve_two_link(result.joints, (4096, 0), bend_sign=sign)

    def test_two_link_reuses_diagonal_pin(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                target = (3000 + 2**-18, sign * 4000)
                chain = ((0, 0), (3000, sign * 4000), target)
                result = solve_two_link(chain, target, bend_sign=sign)
                self.assertEqual(result.joints, chain)
                self.assertEqual(result.residual, 0)

    def test_two_link_rebuilds_diagonal_pin_from_short_link(self):
        short = 2**-18
        for sign in (1, -1):
            with self.subTest(sign=sign):
                target = (3000 + short, sign * 4000)
                chain = [(0, 0), (5000, 0), (5000, short)]
                result = solve_two_link(chain, target, bend_sign=sign)
                self.assertEqual(result.joints[-1], target)
                self.assertEqual(result.residual, 0)
                x, y = result.joints[1]
                self.assertGreater(sign * (target[0]*y - target[1]*x), 0)
                self.assertTrue(math.isclose(math.hypot(x, y), 5000, rel_tol=1e-8))
                self.assertTrue(math.isclose(math.dist((x, y), target), short, rel_tol=1e-8))

    def test_two_link_keeps_reachable_target_exact(self):
        # Normalizing and rescaling (2, 5) rounds its x coordinate down.
        target = (2, 5)
        for chain in ([(0, 0), (4, 0), (7, 0)],
                      [(0, 0), (1, 2.5), (2, 0)],
                      [(0, 0), (4, 10), (6, 5)]):
            with self.subTest(chain=chain):
                result = solve_two_link(chain, target)
                self.assertEqual(result.joints[-1], target)
                self.assertEqual(result.residual, 0)

    def test_two_link_clamps_short_link_near_origin(self):
        short = 1e-13
        chain = [(4096, 0), (0, 0), (short, 0)]
        for side in (1, -1):
            with self.subTest(side=side):
                result = solve_two_link(chain, (side, 0))
                self.assertEqual(result.joints, (chain[0], chain[1], (side*short, 0)))
                self.assertEqual(result.residual, 1-short)

    def test_two_link_flips_nearly_straight_pin(self):
        for root, elbow, target in (
                ((0, 0), (100, -1e-7), (200, 0)),
                ((10, 20), (60 + 2**-25, 70), (210, 220)),
                ((0, 0), (200, -1e-7), (100, 0))):
            pose = (root, elbow, target)
            lengths = [math.dist(a, b) for a, b in zip(pose, pose[1:])]
            for sign in (1, -1):
                with self.subTest(target=target, sign=sign):
                    result = solve_two_link(pose, target, bend_sign=sign)
                    self.assert_pose(result, lengths, target, 0)
                    pose = result.joints
                    self.assertEqual((pose[0], pose[-1]), (root, target))
                    x, y = pose[1]
                    cross = ((target[0]-root[0])*(y-root[1])
                             - (target[1]-root[1])*(x-root[0]))
                    self.assertGreater(sign * cross, 0)
            self.assertEqual(pose[1], elbow)

    def test_two_link_moved_nearly_straight_and_folded_targets(self):
        for chain, target, expected_x in (
                ([(0, 0), (100, -1e-7), (200, 0)], (-200, 0), -100),
                ([(0, 0), (200, -1e-7), (100, 0)], (-100, 0), -200)):
            lengths = [math.dist(a, b) for a, b in zip(chain, chain[1:])]
            for sign in (1, -1):
                with self.subTest(chain=chain, sign=sign):
                    result = solve_two_link(chain, target, bend_sign=sign)
                    self.assert_pose(result, lengths, target, 0)
                    self.assertAlmostEqual(result.joints[1][0], expected_x)
                    self.assertAlmostEqual(result.joints[1][1], -sign * 1e-7, places=18)

    def test_two_link_rejects_reversed_bend_after_translation(self):
        u = 2**-40
        chain = [(0, 0), (50, 7*u/16), (200, 0)]
        for side in (1, -1):
            root = (0, side*4096)
            target = (200, side*(4096 + u))
            with self.subTest(side=side):
                # Both candidate elbows round onto the horizontal through
                # the root. Only one is on the requested side of the axis.
                with self.assertRaisesRegex(ValueError, 'precision.*bend'):
                    solve_two_link(chain, target, root=root, bend_sign=side)
                result = solve_two_link(chain, target, root=root, bend_sign=-side)
                self.assertEqual(result.joints, (root, (50, root[1]), target))

    def test_two_link_rejects_flattened_bend_after_translation(self):
        for height, y in ((2**-44, 4096), (1e-4, 2**42)):
            chain = [(0, 0), (100, height), (200, 0)]
            for sign in (1, -1):
                with self.subTest(height=height, sign=sign):
                    with self.assertRaisesRegex(ValueError, 'precision.*bend'):
                        solve_two_link(chain, (200, y), root=(0, y), bend_sign=sign)

    def test_two_link_rejects_unrepresentable_reflection(self):
        # Both reflected coordinates round back to the original elbow.
        chain = [(0, 0), (1, 1.1), (10, 11)]
        with self.assertRaisesRegex(ValueError, 'precision.*bend'):
            solve_two_link(chain, chain[-1], bend_sign=-1)

        # Reflection across this vertical line exceeds the float range.
        chain = [(1.6e308, 0), (1.3e308, 1), (1.6e308, 2)]
        with self.assertRaisesRegex(ValueError, 'precision'):
            solve_two_link(chain, chain[-1], bend_sign=-1)

    def test_two_link_pin_respects_new_bend_and_root(self):
        chain = [(0, 0), (2, 0), (2, 2)]
        mirrored = solve_two_link(chain, chain[-1], bend_sign=1)
        self.assert_pose(mirrored, [2, 2], chain[-1], 0)
        x, y = mirrored.joints[1]
        self.assertGreater(y, x)
        moved = solve_two_link(chain, chain[-1], root=(2, -2), bend_sign=-1)
        self.assertEqual(moved.joints, ((2, -2), (2, 0), (2, 2)))

    def test_world_precision_cannot_preserve_link(self):
        root = (0, 4096)
        target = (4096, 4096)
        # The smaller link disappears. The larger rounds to a different length.
        for length in (1e-13, 7e-13):
            chain = [(0, 0), (4096, 0), (4096, length)]
            for solver, options in ((solve_two_link, {'bend_sign': 1}),
                                    (solve_two_link, {'bend_sign': -1}),
                                    (solve_fabrik, {})):
                with self.subTest(length=length, solver=solver.__name__, options=options):
                    with self.assertRaisesRegex(ValueError, 'precision'):
                        solver(chain, target, root=root, **options)

    def test_fabrik_checks_interior_link_after_iterations(self):
        chain = [(0, 0), (4096, 0), (4096, 1e-13), (8192, 1e-13)]
        with self.assertRaisesRegex(ValueError, 'precision'):
            solve_fabrik(chain, (9000, 4096), root=(0, 4096), max_iterations=2)

    def test_fabrik_reuses_short_link_at_pin(self):
        b = math.nextafter(4096, 0)
        chain = [(4096, 0), (b, 0), (b, 1)]
        for x in (4096, 4095):
            with self.subTest(x=x):
                elbow = x + (b - 4096)
                target = (elbow, 1)
                result = solve_fabrik(chain, target, root=(x, 0))
                self.assertEqual(result.iterations, 0)
                self.assertEqual(result.joints, ((x, 0), (elbow, 0), target))
                self.assertEqual(result.residual, 0)

    def test_fabrik_reuses_pin_with_small_tip_near_origin(self):
        chain = [(4096, 0), (0, 0), (1e-13, 0)]
        for y in (0, 1):
            with self.subTest(y=y):
                target = (1e-13, y)
                result = solve_fabrik(chain, target, root=(4096, y))
                self.assertEqual(result.iterations, 0)
                self.assertEqual(result.joints, ((4096, y), (0, y), target))

    def test_fabrik_reuses_pin_after_translation_rounds_last_link(self):
        chain = [(4096, 0), (0, 0), (1e-13, 0), (1e-13, 0.2)]
        root = (4096, 1)
        target = (1e-13, 1.2)
        result = solve_fabrik(chain, target, root=root)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.joints, (root, (0, 1), (1e-13, 1), target))
        self.assertEqual(result.residual, 0)

    def test_fabrik_unrepresentable_translation(self):
        chain = [(0, 0), (1e308, 0), (1e308, 1)]
        with self.assertRaisesRegex(ValueError, 'precision'):
            solve_fabrik(chain, (1e308, 1), root=(1e308, 0))

    def test_fabrik_rejects_turn_lost_to_world_rounding(self):
        # The horizontal link loses its vertical step at y=4096, but its
        # length stays within tolerance. The vertical seed needs a pass first.
        for start in ((-1, 0), (0, 1)):
            for turn in (0.0001, -0.0001):
                with self.subTest(start=start, turn=turn):
                    chain = [start, (0, 0), (1e-9, 0)]
                    with self.assertRaisesRegex(ValueError, 'precision.*turn'):
                        solve_fabrik(chain, (1e-9, 4096), root=(-1, 4096),
                                     limits=[(turn, turn)], max_iterations=1)

    def test_fabrik_accepts_equivalent_half_turns(self):
        for turn in (math.pi, -math.pi):
            with self.subTest(turn=turn):
                chain = [(1, 0), (0, 0), (1, 0)]
                result = solve_fabrik(chain, chain[-1], limits=[(turn, turn)])
                self.assertEqual(result.iterations, 0)
                self.assert_pose(result, [1, 1], chain[-1])

    def test_fabrik_preserves_folded_pin_at_pi(self):
        for sign in (1, -1):
            chain = [(0, 0), (1, 0), (0, 0), (0, sign)]
            limits = [(0, math.pi) if sign == 1 else (-math.pi, 0),
                      (-math.pi, math.pi)]
            result = solve_fabrik(chain, chain[-1], limits=limits, max_iterations=1)
            self.assertEqual(result.iterations, 0)
            self.assert_pose(result, [1, 1, 1], chain[-1])

    def test_fabrik_keeps_full_extension_pin(self):
        chain = [(0, 0), (100, 0), (200, 0)]
        result = solve_fabrik(chain, (200, 0))
        self.assertEqual(result.joints, tuple(chain))
        self.assertEqual(result.residual, 0)
        self.assertEqual(result.iterations, 0)

    def test_fabrik_projects_limits_before_accepting_seed(self):
        chain = [(0, 0), (1, 0), (2, 0)]
        result = solve_fabrik(chain, (2, 0), limits=[(math.pi / 2, math.pi / 2)], max_iterations=1)
        a, b, c = result.joints
        turn = math.atan2(c[1]-b[1], c[0]-b[0]) - math.atan2(b[1]-a[1], b[0]-a[0])
        self.assertAlmostEqual(turn, math.pi / 2)

    def test_fabrik_rotates_fixed_turn_to_pin(self):
        chain = [(0, 0), (1, 0), (2, 0)]
        for sign in (1, -1):
            with self.subTest(sign=sign):
                turn = sign * math.pi / 2
                target = (1, -sign)
                result = solve_fabrik(chain, target, limits=[(turn, turn)])
                self.assert_pose(result, [1, 1], target, 1e-12)
                x, y = result.joints[1]
                self.assertAlmostEqual(x, 0)
                self.assertAlmostEqual(y, -sign)

    def test_fabrik_rotates_bounded_chain_about_moved_root(self):
        chain = [(0, 0), (1, 0), (2, 0), (3, 0)]
        root = (10, 20)
        target = (11, 18)
        limits = [(0, 0), (0.2, math.pi / 2)]
        result = solve_fabrik(chain, target, root=root, limits=limits)
        self.assert_pose(result, [1]*3, target, 1e-5)
        self.assertEqual(result.joints[0], root)
        for i in (1, 2):
            x, y = result.joints[i]
            self.assertAlmostEqual(x, root[0], delta=1e-5)
            self.assertAlmostEqual(y, root[1]-i, delta=1e-5)

    def test_fabrik_one_sided_turn_from_straight_chain(self):
        chain = [(0, 0), (1, 0), (2, 0)]
        for sign in (1, -1):
            bounds = sorted((0, sign * math.pi / 2))
            for target in ((1, -sign), (1.5, 0)):
                with self.subTest(sign=sign, target=target):
                    result = solve_fabrik(chain, target, limits=[bounds])
                    self.assert_pose(result, [1, 1], target, 1e-5)
                    x, y = result.joints[1]
                    self.assertGreater(sign * (x*target[1] - y*target[0]), 0)

    def test_fabrik_coincident_joints_in_backward_pass(self):
        for sign in (1, -1):
            chain = [(0, 0), (1, 0), (2, 0), (3, 0), (3, sign)]
            with self.subTest(sign=sign):
                result = solve_fabrik(chain, (3, 0))
                self.assert_pose(result, [1]*4, (3, 0), 1e-5)
                self.assertLess(sign * result.joints[-2][1], 0)

        # Moving the last link puts its parent on the preceding joint.
        chain = [(0, 0), (1, 0), (2, 0), (2, 1), (3, 1)]
        first = solve_fabrik(chain, (2, -1), max_iterations=1)
        self.assertLess(first.joints[2][1], 0)
        result = solve_fabrik(chain, (2, -1))
        self.assert_pose(result, [1]*4, (2, -1), 1e-5)

    def test_fabrik_collinear_and_root(self):
        chain = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        for target in ((2, 1), (2, 0), (0, 0)):
            with self.subTest(target=target):
                self.assert_pose(solve_fabrik(chain, target), [1]*4, target)
        result = solve_fabrik(chain, (8, 0))
        self.assertAlmostEqual(result.residual, 4)

    def test_fabrik_aims_when_target_displacement_overflows(self):
        cases = (
            ([(-1e308, 0), (-1e308, 5e307), (-1e308, 1e308)], (1e308, 5e307), (4, 1)),
            ([(-7e307, -7e307), (-1.1e308, -7e307), (-1.5e308, -7e307)], (6e307, 6e307), (1, 1)),
        )
        for chain, target, axis in cases:
            length = math.dist(chain[0], chain[1])
            step = [length * (component / math.hypot(*axis)) for component in axis]
            for limits in (None, [(0, 0)]):
                with self.subTest(target=target, limits=limits):
                    result = solve_fabrik(chain, target, limits=limits)
                    self.assertEqual(result.joints[0], chain[0])
                    for i, actual in enumerate(result.joints[1:], 1):
                        expected = tuple(coord + i*d for coord, d in zip(chain[0], step))
                        self.assertLessEqual(math.dist(actual, expected), length * 1e-7)
                    self.assertEqual(result.residual, math.dist(result.joints[-1], target))
                    self.assertTrue(math.isfinite(result.residual))

    def test_fabrik_aims_when_tip_distance_overflows(self):
        cases = (
            ([(-1e308, 0), (-1e308, 1e307), (-1e308, 2e307)], (1e308, 0), (1, 0)),
            ([(-1e308, 0), (-1.1e308, 0), (-1.2e308, 0)], (1e308, 0), (1, 0)),
            ([(-1e308, -1e308), (-1e308, -9e307), (-1e308, -8e307)], (1e308, 1e308), (1, 1)),
        )
        for chain, target, axis in cases:
            length = math.dist(chain[0], chain[1])
            step = [length * (component / math.hypot(*axis)) for component in axis]
            for limits in (None, [(0, 0)]):
                with self.subTest(chain=chain, target=target, limits=limits):
                    result = solve_fabrik(chain, target, limits=limits)
                    self.assertEqual(result.joints[0], chain[0])
                    for i, actual in enumerate(result.joints[1:], 1):
                        expected = tuple(coord + i*d for coord, d in zip(chain[0], step))
                        self.assertLessEqual(math.dist(actual, expected), length * 1e-7)
                    self.assertTrue(math.isinf(result.residual))

        # A constrained bent chain also rotates to aim its tip at the target.
        chain = [(-1e308, 0), (-1e308, 1e307), (-1e308, 2e307)]
        result = solve_fabrik(chain, (1e308, 0), limits=[(math.pi / 2, math.pi / 2)])
        self.assertEqual(result.joints[0], chain[0])
        expected_tip = (-1e308 + math.sqrt(2) * 1e307, 0.0)
        self.assertLessEqual(math.dist(result.joints[-1], expected_tip), 1e307 * 1e-7)
        self.assertTrue(math.isinf(result.residual))

    def test_fabrik_collinear_perturbation_avoids_overflow(self):
        cases = (
            ([(1.79e308, 0.0), (1.79e308, -7e307), (1.79e308, -1.4e308)],
             (1.79e308, -1e308)),
            ([(-1.79e308, 0.0), (-1.79e308, 7e307), (-1.79e308, 1.4e308)],
             (-1.79e308, 1e308)),
            # Both +scale and -scale overflow near (+float_max, +float_max);
            # shrinking the perturbation keeps the chain finite and solvable.
            ([(1.795e308, 1.795e308), (1.794e308, 1.794e308), (1.0e308, 1.0e308)],
             (1.0005e308, 1.0005e308)),
        )
        for chain, target in cases:
            lengths = [math.dist(a, b) for a, b in zip(chain, chain[1:])]
            with self.subTest(chain=chain, target=target):
                result = solve_fabrik(chain, target)
                self.assertEqual(result.joints[0], chain[0])
                for a, b, length in zip(result.joints, result.joints[1:], lengths):
                    self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
                self.assertEqual(result.residual, math.dist(result.joints[-1], target))
                self.assertLessEqual(result.residual, sum(lengths) * 1e-7)

        # A constrained chain near float max also stays finite when align_tip rotates it.
        chain = [(1.79e308, 0.0), (1.79e308, -7e307), (1.79e308, -1.4e308)]
        target = (1.79e308, -1e308)
        result = solve_fabrik(chain, target, limits=[(0, math.pi / 2)])
        self.assertEqual(result.joints[0], chain[0])
        self.assertEqual(result.residual, math.dist(result.joints[-1], target))
        self.assertLessEqual(result.residual, 1.4e308 * 1e-7)

    def test_fabrik_reaches_pins_when_backward_joints_would_overflow(self):
        cases = (
            ([(1e308, 0), (1.75e308, 0), (1e308, 0)], (1.6e308, 1e307), None, None),
            ([(0, 0), (7.5e307, 0), (0, 0)], (1.6e308, 1e307), (1e308, 0), None),
            ([(1.79e308, 0), (1.79e308, -5e307), (1.79e308, -1e308),
              (1.79e308, -1.5e308)], (1.75e308, -1e308), None, None),
            ([(1.79e308, 0), (1.79e308, -5e307), (1.79e308, -1e308),
              (1.79e308, -1.5e308)], (1.75e308, -1e308), None, [(-2.9, 2.9)]*2),
        )
        for chain, target, root, limits in cases:
            lengths = [math.dist(a, b) for a, b in zip(chain, chain[1:])]
            tolerance = sum(lengths) * 1e-10
            for sign in (1, -1):
                reflected = [(sign*x, y) for x, y in chain]
                pin = (sign*target[0], target[1])
                anchor = (sign*root[0], root[1]) if root is not None else reflected[0]
                with self.subTest(chain=reflected, pin=pin, root=anchor, limits=limits):
                    result = solve_fabrik(reflected, pin, root=anchor, limits=limits,
                                          tolerance=tolerance)
                    self.assertEqual(result.joints[0], anchor)
                    self.assertTrue(all(math.isfinite(c) for p in result.joints for c in p))
                    for a, b, length in zip(result.joints, result.joints[1:], lengths):
                        self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
                    if limits is not None:
                        headings = [math.atan2(b[1]-a[1], b[0]-a[0])
                                    for a, b in zip(result.joints, result.joints[1:])]
                        for a, b, (lo, hi) in zip(headings, headings[1:], limits):
                            turn = math.remainder(b-a, math.tau)
                            self.assertLessEqual(lo, turn)
                            self.assertLessEqual(turn, hi)
                    self.assertEqual(result.residual, math.dist(result.joints[-1], pin))
                    self.assertLessEqual(result.residual, tolerance)

    def test_fabrik_keeps_subnormal_link_when_steps_are_finite(self):
        step = math.ulp(0.0)
        chain = [(0, 0), (1.75e308, 0), (1.75e308, step)]
        target = (1.75e308, -step)
        result = solve_fabrik(chain, target, tolerance=step, max_iterations=2)
        self.assertEqual(result.joints, (*chain[:2], target))
        self.assertEqual(result.residual, 0.0)

    def test_fabrik_rotated_straight_seeds_close_at_root(self):
        for ux, uy in ((0, 1), (0, -1), (0.6, 0.8), (-0.8, 0.6), (-1, 0)):
            with self.subTest(direction=(ux, uy)):
                chain = [(ux*d, uy*d) for d in (0, 100, 200, 300, 450)]
                result = solve_fabrik(chain, chain[0])
                self.assert_pose(result, [100, 100, 100, 150], chain[0], 1e-5)

    def test_fabrik_rotated_straight_seed_rounding(self):
        for dx, dy, origin in ((2930, 7700, (0, 0)),
                               (-7700, 2930, (100000, -200000))):
            with self.subTest(direction=(dx, dy), origin=origin):
                chain = [(origin[0] + dx*i, origin[1] + dy*i) for i in range(5)]
                target = (origin[0] + 3.5*dx, origin[1] + 3.5*dy)
                result = solve_fabrik(chain, target)
                self.assert_pose(result, [math.hypot(dx, dy)]*4, target, 1e-5)

    def test_relative_limits_and_unreachable_pin(self):
        chain = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        limits = [(0, 0)] * 3
        result = solve_fabrik(chain, (0, 2), limits=limits)
        self.assertGreater(result.residual, 0)
        for a, b, c in zip(result.joints, result.joints[1:], result.joints[2:]):
            u = (b[0]-a[0], b[1]-a[1]); v = (c[0]-b[0], c[1]-b[1])
            self.assertAlmostEqual(math.atan2(u[0]*v[1]-u[1]*v[0], u[0]*v[0]+u[1]*v[1]), 0)
        self.assertAlmostEqual(result.residual, math.dist(result.joints[-1], (0, 2)))

    def test_nonzero_limits_and_iteration_budget(self):
        chain = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        limits = [(0.2, 0.5), (-0.7, -0.3), (0.1, 0.4)]
        result = solve_fabrik(chain, (10, 1), limits=limits, max_iterations=3)
        self.assertEqual(result.iterations, 3)
        for i, (a, b, c) in enumerate(zip(result.joints, result.joints[1:], result.joints[2:])):
            u = (b[0]-a[0], b[1]-a[1]); v = (c[0]-b[0], c[1]-b[1])
            angle = math.atan2(u[0]*v[1]-u[1]*v[0], u[0]*v[0]+u[1]*v[1])
            self.assertGreaterEqual(angle, limits[i][0]-1e-12)
            self.assertLessEqual(angle, limits[i][1]+1e-12)
        self.assertAlmostEqual(result.residual, math.dist(result.joints[-1], (10, 1)))

    def test_moving_root_leaves_only_old_tip_off_axis(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                pin = (300, sign * 100)
                root = (-50, pin[1])
                chain = [(0, 0), (100, 0), (200, 0), (300, 0), pin]
                result = solve_fabrik(chain, pin, root=root)
                self.assertEqual(result.joints[0], root)
                self.assert_pose(result, [100]*4, pin, 1e-5)
                self.assertLess(sign * (result.joints[-2][1] - pin[1]), 0)

    def test_moving_root_uses_previous_pose(self):
        pose = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        pin = (2, 1)
        for root in ((0, 0), (.2, .1), (.4, .2)):
            result = solve_fabrik(pose, pin, root=root)
            pose = result.joints
            self.assertEqual(pose[0], root)
            self.assert_pose(result, [1]*4, pin)

    def test_integer_coordinates_must_survive_float_conversion(self):
        n = 2**53
        chain = [(n-2, 0), (n-1, 0), (n, 0)]
        for solver in (solve_two_link, solve_fabrik):
            for joints, target, root in (
                    (chain, (n+1, 0), None),
                    (chain, (2**1024, 0), None),
                    (chain[:-1] + [(n+1, 0)], (n, 0), None),
                    ([(0, 0), (1, 0), (2, 0)], (2, -n), (0, -n-1))):
                with self.subTest(solver=solver.__name__, joints=joints, target=target, root=root):
                    with self.assertRaisesRegex(ValueError, 'exactly'):
                        solver(joints, target, root=root)

            # Even above 2**53, some integer coordinates are still exact.
            exact = [(n, 0), (n+2, 0), (n+4, 0)]
            self.assertEqual(solver(exact, exact[-1]).joints, tuple(exact))

    def test_invalid_inputs(self):
        for chain in ([(0, 0), (0, 0), (1, 0)], [(0, 0), (float('nan'), 0), (1, 0)]):
            for solver in (solve_two_link, solve_fabrik):
                with self.assertRaises(ValueError):
                    solver(chain, (1, 1))
        with self.assertRaises(ValueError):
            solve_two_link([(0, 0), (1, 0), (2, 0)], (1, 1), bend_sign=0)
        with self.assertRaises(ValueError):
            solve_fabrik([(0, 0), (1, 0), (2, 0)], (1, 1), limits=[(1, -1)])

    def test_sequence_pins_foot_while_root_moves_without_length_drift(self):
        pin = (2.0, 1.0)
        roots = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0)]
        seed = [(0.0, 0.0), (2.0, 0.0), (4.0, 0.0)]
        original_seed = [point[:] for point in seed]
        original_roots = [point[:] for point in roots]
        lengths = [math.dist(a, b) for a, b in zip(seed, seed[1:])]

        results = solve_sequence(seed, roots, pin)

        self.assertEqual(len(results), len(roots))
        for root, result in zip(roots, results):
            self.assertEqual(result.joints[0], tuple(root))
            self.assertEqual(result.joints[-1], pin)
            self.assertLessEqual(result.residual, 1e-4)
            self.assertTrue(result.reachable)
            for a, b, length in zip(result.joints, result.joints[1:], lengths):
                self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
        self.assertEqual(seed, original_seed)
        self.assertEqual(roots, original_roots)

    def test_sequence_keeps_four_link_joint_limits(self):
        seed = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        roots = [(0, 0), (0.1, 0.05), (0.2, 0.1)]
        pin = (2.2, 2.0)
        limits = [(0.0, math.pi / 2)] * 3
        results = solve_sequence(seed, roots, pin, limits=limits, tolerance=1e-4)

        for result in results:
            self.assertEqual(len(result.joints), 5)
            for a, b, length in zip(result.joints, result.joints[1:], [1.0] * 4):
                self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
            headings = [math.atan2(b[1]-a[1], b[0]-a[0])
                        for a, b in zip(result.joints, result.joints[1:])]
            for before, after, (lo, hi) in zip(headings, headings[1:], limits):
                turn = math.remainder(after-before, math.tau)
                self.assertGreaterEqual(turn, lo-1e-12)
                self.assertLessEqual(turn, hi+1e-12)

    def test_sequence_reports_unreachable_then_recovers(self):
        seed = [(0, 0), (2, 0), (4, 0)]
        roots = [(0, 0), (6, 0), (7, 0)]
        pin = (10, 0)
        results = solve_sequence(seed, roots, pin)

        self.assertFalse(results[0].reachable)
        self.assertAlmostEqual(results[0].residual, 6)
        self.assertTrue(results[1].reachable)
        self.assertLessEqual(results[1].residual, 1e-4)
        self.assertTrue(results[2].reachable)
        self.assertLessEqual(results[2].residual, 1e-4)
        for result in results:
            for a, b, length in zip(result.joints, result.joints[1:], [2, 2]):
                self.assertTrue(math.isclose(math.dist(a, b), length, rel_tol=1e-8))
            self.assertEqual(result.residual, math.dist(result.joints[-1], pin))

    def test_sequence_repeated_roots_and_single_pose(self):
        seed = [(0, 0), (2, 0), (4, 0)]
        roots = [(0, 0), (0, 0), (0, 0)]
        results = solve_sequence(seed, roots, (2, 1), bend_sign=-1)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].joints, results[1].joints)
        self.assertEqual(results[1].joints, results[2].joints)
        for result in results:
            self.assertLessEqual(result.residual, 1e-4)
            self.assertGreater(-result.joints[1][1], 0)

    def test_sequence_rejects_invalid_inputs_and_work_budgets(self):
        seed = [(0, 0), (1, 0), (2, 0)]
        roots = [(0, 0), (0.1, 0)]
        for bad_roots in ([], [(0, 0), (float('nan'), 0)], [(0, 0), (1,)]):
            with self.subTest(roots=bad_roots), self.assertRaises(ValueError):
                solve_sequence(seed, bad_roots, (1, 1))
        for bad_pin in ((float('inf'), 0), (0,), 'pin'):
            with self.subTest(pin=bad_pin), self.assertRaises(ValueError):
                solve_sequence(seed, roots, bad_pin)
        for options in ({'bend_sign': 0}, {'max_iterations': 0},
                        {'max_frames': 1},
                        {'max_iterations': 2, 'max_total_iterations': 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                solve_sequence(seed, roots, (1, 1), **options)
        with self.assertRaises(ValueError):
            solve_sequence(seed, roots, (1, 1), limits=[(0, 1), (0, 1)])


if __name__ == '__main__':
    unittest.main()
