"""Sampled NLA rotation composition, checked on all three basis vectors."""
from itertools import product
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nla_evaluator import compose_rotation
from rig_errors import RigError
from rig_math import axis_angle, qmatrix, qmul


class SampledRotationTests(unittest.TestCase):
    def assert_orientation(self, actual, expected):
        np.testing.assert_allclose(qmatrix(actual) @ np.eye(3), expected @ np.eye(3), atol=1e-12)

    def test_add_uses_local_delta_in_noncommuting_order(self):
        base = axis_angle([1, 0, 0], .7)
        delta = axis_angle([0, 1, 0], 1.1)
        edited = qmul(base, delta)
        underlying = axis_angle([0, 0, 1], -.8)
        for weight in (0, .5, 1):
            with self.subTest(weight=weight):
                expected = qmatrix(underlying) @ qmatrix(axis_angle([0, 1, 0], 1.1 * weight))
                self.assert_orientation(compose_rotation(underlying, edited, weight, 'ADD', base=base), expected)

    def test_antipodal_and_replace_shortest_arc(self):
        base = axis_angle([1, 0, 0], .6)
        underlying = axis_angle([0, 0, 1], -.4)
        for weight in (0, .3, 1):
            self.assert_orientation(compose_rotation(underlying, -base, weight, 'ADD', base=base), qmatrix(underlying))
        a = axis_angle([0, 0, 1], math.radians(-10))
        b = -axis_angle([0, 0, 1], math.radians(12))
        for weight in (0, .5, 1):
            expected = qmatrix(axis_angle([0, 0, 1], math.radians(-10 + 22 * weight)))
            self.assert_orientation(compose_rotation(a, b, weight, 'REPLACE'), expected)

    def test_numpy_weights_match_python_floats(self):
        identity = [0, 0, 0, 1]
        edited = [1, 0, 0, 0]
        for mode, dtype, value in product(('ADD', 'REPLACE'), (np.float16, np.float32), (0, .3, 1)):
            with self.subTest(mode=mode, dtype=dtype, value=value):
                weight = dtype(value)
                expected = compose_rotation(identity, edited, float(weight), mode, base=identity)
                actual = compose_rotation(identity, edited, weight, mode, base=identity)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

    def test_half_turn_midpoint_is_independent_of_input_signs(self):
        identity = np.array([0, 0, 0, 1])
        x_turn = np.array([1, 0, 0, 0])
        for reference, axis in ((identity, [1, 0, 0]), (x_turn, [0, 1, 0]), (x_turn, [0, 0, 1])):
            edited = qmul(reference, [*axis, 0])
            midpoint = qmatrix(axis_angle(axis, math.pi / 2))
            for u, e in product((1, -1), repeat=2):
                with self.subTest(mode='REPLACE', axis=axis, u=u, e=e):
                    result = compose_rotation(u * reference, e * edited, .5, 'REPLACE')
                    self.assert_orientation(result, qmatrix(reference) @ midpoint)
                for b in (1, -1):
                    with self.subTest(mode='ADD', axis=axis, u=u, e=e, b=b):
                        result = compose_rotation(u * identity, e * edited, .5, 'ADD', base=b * reference)
                        self.assert_orientation(result, midpoint)

    def test_smoothstep_sampled_transition(self):
        underlying = axis_angle([1, 0, 0], .4)
        base = axis_angle([0, 0, 1], .3)
        edited = qmul(base, axis_angle([0, 1, 0], .8))
        for i in range(9):
            t = i / 8
            weight = t * t * (3 - 2 * t)
            expected = qmatrix(underlying) @ qmatrix(axis_angle([0, 1, 0], .8 * weight))
            self.assert_orientation(compose_rotation(underlying, edited, weight, 'ADD', base=base), expected)

    def test_small_angles_follow_spherical_interpolation(self):
        identity = np.array([0., 0., 0., 1.])
        for angle in (.06, .001, 1e-10):
            edited = axis_angle([1, 0, 0], angle)
            for weight in (.25, .7):
                expected = axis_angle([1, 0, 0], angle * weight)
                for sign in (1, -1):
                    for mode in ('ADD', 'REPLACE'):
                        with self.subTest(angle=angle, weight=weight, sign=sign, mode=mode):
                            actual = compose_rotation(identity, sign * edited, weight, mode, base=identity)
                            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

    def test_mixed_component_half_turn_and_nearby_arcs(self):
        t = 2**-30
        reference = np.array([t, .6, -t, .8])
        half_turn = np.array([t, .8, t, -.6])
        identity = np.array([0., 0., 0., 1.])
        # Positive and negative offsets must take opposite shortest arcs;
        # only the exact tie uses the canonical positive local axis.
        for offset in (0., 2**-25, -2**-25):
            edited = half_turn + offset * reference
            edited /= np.linalg.norm(edited)
            angle = math.atan2(1., abs(offset)) * (1 if offset >= 0 else -1)
            midpoint = qmatrix(axis_angle([0, 1, 0], angle))
            for r, e in product((1, -1), repeat=2):
                with self.subTest(offset=offset, r=r, e=e, mode='ADD'):
                    actual = compose_rotation(identity, e * edited, .5, 'ADD', base=r * reference)
                    self.assert_orientation(actual, midpoint)
                with self.subTest(offset=offset, r=r, e=e, mode='REPLACE'):
                    actual = compose_rotation(r * reference, e * edited, .5, 'REPLACE')
                    self.assert_orientation(actual, qmatrix(reference) @ midpoint)

    def check_midpoint(self, reference, edited, axis):
        midpoint = qmatrix(axis_angle(axis, math.pi / 2))
        for r, e in product((1, -1), repeat=2):
            with self.subTest(r=r, e=e, mode='ADD'):
                actual = compose_rotation([0, 0, 0, 1], e * edited, .5, 'ADD', base=r * reference)
                self.assert_orientation(actual, midpoint)
            with self.subTest(r=r, e=e, mode='REPLACE'):
                actual = compose_rotation(r * reference, e * edited, .5, 'REPLACE')
                self.assert_orientation(actual, qmatrix(reference) @ midpoint)

    def test_half_turn_before_normalization_and_adjacent_dots(self):
        reference = np.full(4, .5)
        scale = 2877269 / 16777216
        for direction in (0, -1, 1):
            with self.subTest(direction=direction):
                edited = np.array([1, 2, 2, -5]) * scale
                if direction:
                    edited[0] = math.nextafter(scale, direction)
                axis = np.array([3, 4, 3])
                self.check_midpoint(reference, edited, -axis if direction < 0 else axis)

    def test_half_turn_axis_and_dot_survive_product_underflow(self):
        t = 2.0**-600
        # The dot is zero and local X is positive t squared, so keep negative Y.
        self.check_midpoint(np.array([0, t, 0, 1]), np.array([0, -1, -t, t]), [0, -1, 0])
        # A negative dot of -t squared takes precedence over positive local X.
        self.check_midpoint(np.array([-t, 0, 0, 1]), np.array([t, 1, 0, 0]), [0, -1, 0])

    def test_invalid_inputs_rejected_even_at_endpoints(self):
        identity = [0, 0, 0, 1]
        for bad in ([0, 0, 0, 0], [0, 0, 0, 2], [float('nan'), 0, 0, 1], [float('inf'), 0, 0, 1]):
            for position in ('underlying', 'edited', 'base'):
                args = dict(underlying=identity, edited=identity, base=identity, weight=0, mode='ADD')
                args[position] = bad
                with self.subTest(bad=bad, position=position), self.assertRaises(RigError):
                    compose_rotation(**args)
        for weight in (-.01, 1.01, float('nan'), float('inf')):
            with self.subTest(weight=weight), self.assertRaises(RigError):
                compose_rotation(identity, identity, weight, 'REPLACE')
        with self.assertRaises(RigError):
            compose_rotation(identity, identity, .5, 'ADD')
        with self.assertRaises(RigError):
            compose_rotation(identity, identity, .5, 'MULTIPLY')


if __name__ == '__main__':
    unittest.main()
