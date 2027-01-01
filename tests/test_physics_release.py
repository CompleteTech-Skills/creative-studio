from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_release import estimate_release


def z_rotation(angle):
    return [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]


def rotate_z(point, angle):
    x, y, z = point
    return [x * math.cos(angle) - y * math.sin(angle),
            x * math.sin(angle) + y * math.cos(angle), z]


def sample(time, position, angle=0.0, attachment=(0.0, 0.0, 0.0), sign=1):
    q = z_rotation(angle)
    return {'time': time, 'position': list(position),
            'rotation': [sign * value for value in q],
            'attachment_offset': list(attachment)}


class PhysicsReleaseTests(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected, places=9):
        self.assertEqual(len(actual), len(expected))
        for value, wanted in zip(actual, expected):
            self.assertAlmostEqual(value, wanted, places=places)

    def test_constant_translation_recovers_com_velocity_and_keeps_release_pose(self):
        samples = [sample(Fraction(0), (1, 2, 3)),
                   sample(Fraction(1, 2), (2, 0, 4)),
                   sample(Fraction(1), (3, -2, 5))]
        result = estimate_release(samples, center_of_mass_offset=(0.25, 0, 0), mass=2)
        self.assertVectorAlmostEqual(result['release_position'], [3, -2, 5])
        self.assertVectorAlmostEqual(result['release_rotation'], [0, 0, 0, 1])
        self.assertVectorAlmostEqual(result['linear_velocity'], [2, -4, 2])
        self.assertVectorAlmostEqual(result['angular_velocity'], [0, 0, 0])
        self.assertEqual(result['sample_times'], [Fraction(0), Fraction(1, 2), Fraction(1)])
        self.assertEqual(result['sample_count'], 3)

    def test_rotating_grip_with_offset_prop_and_com_uses_center_trajectory(self):
        grip_offset = (1.0, 0.0, 0.0)
        com_offset = (0.0, 0.5, 0.0)
        # A fixed body origin at (2, 3, 0) turns at 1 rad/s. The grip is
        # one meter along the rotating body x axis from that origin.
        def grip_at(t):
            angle = float(t)
            offset = rotate_z(grip_offset, angle)
            return sample(t, [2 + offset[0], 3 + offset[1], 0], angle, grip_offset)
        result = estimate_release([grip_at(Fraction(0)), grip_at(Fraction(1))],
                                  center_of_mass_offset=com_offset, mass=1)
        # COM is one half meter along rotating local y. Its chord velocity over
        # this one-second interval is the finite-difference oracle.
        com0 = [2, 3.5, 0]
        com1_offset = rotate_z(com_offset, 1.0)
        com1 = [2 + com1_offset[0], 3 + com1_offset[1], 0]
        expected_velocity = [com1[i] - com0[i] for i in range(3)]
        self.assertVectorAlmostEqual(result['release_position'], [2, 3, 0])
        self.assertVectorAlmostEqual(result['linear_velocity'], expected_velocity)
        self.assertVectorAlmostEqual(result['angular_velocity'], [0, 0, 1])

    def test_equivalent_sign_flipped_quaternions_preserve_shortest_rotation(self):
        samples = [sample(Fraction(0), (0, 0, 0), 0.2),
                   sample(Fraction(1), (0, 0, 0), 0.8, sign=-1)]
        result = estimate_release(samples)
        self.assertVectorAlmostEqual(result['angular_velocity'], [0, 0, 0.6])
        self.assertVectorAlmostEqual(result['release_rotation'], z_rotation(0.8))

    def test_uneven_rational_times_use_exact_interval(self):
        samples = [sample(Fraction(0), (0, 0, 0)),
                   sample(Fraction(1, 3), (1, 2, 0)),
                   sample(Fraction(7, 6), (3.5, 7, 0))]
        result = estimate_release(samples)
        self.assertVectorAlmostEqual(result['linear_velocity'], [3, 6, 0])
        self.assertEqual(result['sample_times'], [Fraction(0), Fraction(1, 3), Fraction(7, 6)])

    def test_center_impulse_adds_impulse_over_validated_mass(self):
        samples = [sample(Fraction(0), (0, 0, 0)), sample(Fraction(1), (2, 0, 0))]
        result = estimate_release(samples, mass=4, center_impulse=(8, -4, 0))
        self.assertVectorAlmostEqual(result['linear_velocity'], [4, -1, 0])
        # Under free flight, the returned center velocity predicts the same
        # analytical displacement for any positive post-release duration.
        duration = 3.0
        self.assertVectorAlmostEqual([duration * v for v in result['linear_velocity']],
                                     [12, -3, 0])

    def test_rejects_insufficient_history_and_ambiguous_half_turn(self):
        with self.assertRaises((ValueError, TypeError)):
            estimate_release([sample(Fraction(0), (0, 0, 0))])
        with self.assertRaises((ValueError, TypeError)):
            estimate_release([sample(Fraction(0), (0, 0, 0)),
                              sample(Fraction(1), (0, 0, 0), math.pi)])

    def test_rejects_invalid_scales_and_nonpositive_mass(self):
        samples = [sample(Fraction(0), (0, 0, 0)), sample(Fraction(1), (1, 0, 0))]
        for bad in (0, -1, float('nan'), float('inf')):
            with self.subTest(scale=bad), self.assertRaises((ValueError, TypeError)):
                estimate_release(samples, scale=bad)
        for bad in (0, -1, float('nan'), float('inf')):
            with self.subTest(mass=bad), self.assertRaises((ValueError, TypeError)):
                estimate_release(samples, mass=bad, center_impulse=(1, 0, 0))


if __name__ == '__main__':
    unittest.main()
