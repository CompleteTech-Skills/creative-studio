from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_timing import clock, interpolate


class PhysicsClockAcceptanceTests(unittest.TestCase):
    def test_acceptance_rejects_missing_and_extra_brackets(self):
        real_clock = clock
        for length in (0, 5, 8):
            with self.subTest(length=length):
                def malformed_clock(world):
                    result = real_clock(world)
                    brackets = result['sample_brackets']
                    result['sample_brackets'] = (brackets + brackets[:1])[:length]
                    return result

                with patch(__name__ + '.clock', side_effect=malformed_clock):
                    with self.assertRaises(AssertionError):
                        self.test_fractional_clock_matches_independent_rational_schedule()

    def test_fractional_clock_matches_independent_rational_schedule(self):
        fps = Fraction(7, 3)
        step = Fraction(2, 5) / 2
        start, end = 2, 9
        world = {
            'fps': {'numerator': fps.numerator, 'denominator': fps.denominator},
            'frame_range': {'start': start, 'end': end},
            'solver': {
                'backend': 'pybullet', 'fixed_step': {'numerator': 2, 'denominator': 5},
                'substeps': 2,
            },
        }
        actual = clock(world)
        # The oracle is deliberately expressed only with Fraction arithmetic.
        times = [Fraction(frame, 1) / fps for frame in range(start, end)]
        expected_brackets = []
        for frame, timestamp in zip(range(start, end), times):
            scaled = timestamp / step
            lower = scaled.numerator // scaled.denominator
            alpha = scaled - lower
            upper = lower if alpha == 0 else lower + 1
            expected_brackets.append((frame, timestamp, lower, upper, alpha))
        terminal = Fraction(end - 1, 1) / fps
        steps = terminal // step + bool(terminal % step)

        self.assertEqual(actual['sample_count'], end - start)
        self.assertEqual(actual['first_sample_time'], {'numerator': times[0].numerator, 'denominator': times[0].denominator})
        self.assertEqual(actual['last_sample_time'], {'numerator': terminal.numerator, 'denominator': terminal.denominator})
        self.assertEqual(actual['solver_steps'], steps)
        self.assertEqual(actual['computed_terminal_time'], {
            'numerator': (steps * step).numerator, 'denominator': (steps * step).denominator,
        })
        self.assertEqual(len(actual['sample_brackets']), len(expected_brackets))
        for got, (frame, timestamp, lower, upper, alpha) in zip(actual['sample_brackets'], expected_brackets):
            self.assertEqual(got['frame'], frame)
            self.assertEqual(got['time'], {'numerator': timestamp.numerator, 'denominator': timestamp.denominator})
            self.assertEqual((got['lower'], got['upper']), (lower, upper))
            self.assertEqual(got['alpha'], {'numerator': alpha.numerator, 'denominator': alpha.denominator})
        self.assertTrue(any(alpha == 0 for _, _, _, _, alpha in expected_brackets))
        self.assertTrue(any(0 < alpha < 1 for _, _, _, _, alpha in expected_brackets))

    def test_negated_quaternion_and_distinct_rotation_interpolation(self):
        identity = {'id': 'body', 'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1]}
        negated = {'id': 'body', 'translation': [2, 0, 0], 'rotation': [0, 0, 0, -1]}
        same = interpolate(identity, negated, Fraction(1, 2))
        self.assertEqual(same['rotation'], [0, 0, 0, 1])
        self.assertEqual(interpolate(identity, negated, Fraction(0))['rotation'], identity['rotation'])
        self.assertEqual(interpolate(identity, negated, Fraction(1))['rotation'], identity['rotation'])

        # These endpoint quaternions are 120 degrees apart; halfway must be
        # the 60 degree short arc, not the long path around the sphere.
        left = {'id': 'body', 'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1]}
        right = {'id': 'body', 'translation': [0, 0, 0], 'rotation': [0, 0, math.sqrt(3) / 2, 0.5]}
        for alpha, endpoint in ((Fraction(0), left['rotation']), (Fraction(1), right['rotation'])):
            actual = interpolate(left, right, alpha)['rotation']
            for actual_component, endpoint_component in zip(actual, endpoint):
                self.assertAlmostEqual(actual_component, endpoint_component)
        middle = interpolate(left, right, Fraction(1, 2))['rotation']
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in middle)), 1.0)
        self.assertAlmostEqual(middle[2], 0.5)
        self.assertAlmostEqual(middle[3], math.sqrt(3) / 2)


if __name__ == '__main__':
    unittest.main()
