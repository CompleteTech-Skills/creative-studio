"""Numerical acceptance coverage for BVH Euler channel order and basis conversion."""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_bvh import read_bvh
from rig_math import qmatrix


def elementary(axis, degrees):
    """Independent elementary right-handed rotation matrix."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == 'X':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'Y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def expected_rotation(order, angles):
    result = np.eye(3)
    for axis, angle in zip(order, angles):
        result = result @ elementary(axis, angle)
    return result


def fixture(root_order, child_order, child_angles=(23, -37, 51), root_angles=(31, -47, 62)):
    root_channels = ('Xposition', 'Yposition', 'Zposition') + tuple(a + 'rotation' for a in root_order)
    child_channels = tuple(a + 'rotation' for a in child_order)
    root_values = (120, -250, 340) + root_angles
    child_values = child_angles
    header = f'''HIERARCHY
ROOT Root
{{
 OFFSET 10 20 -30
 CHANNELS 6 {' '.join(root_channels)}
 JOINT Child
 {{
  OFFSET 0 40 0
  CHANNELS 3 {' '.join(child_channels)}
  End Site {{ OFFSET 0 10 0 }}
 }}
}}
MOTION
Frames: 2
Frame Time: 0.125
'''
    row0 = root_values + child_values
    row1 = (220, -150, 40) + (11, 29, -43) + (-19, 41, 67)
    return header + ' '.join(map(str, row0)) + '\n' + ' '.join(map(str, row1)) + '\n'


class BvhEulerOrdersAcceptance(unittest.TestCase):
    def setUp(self):
        # Proper, nonidentity source-to-canonical basis: +90 degrees around Y.
        self.basis = elementary('Y', 90)

    def read(self, root_order, child_order, child_angles=(23, -37, 51), root_angles=(31, -47, 62)):
        return read_bvh(fixture(root_order, child_order, child_angles, root_angles).encode('ascii'),
                        source_unit='cm', source_basis=self.basis)

    def test_all_six_orders_match_independent_matrix_products(self):
        for order in itertools.permutations('XYZ'):
            order = ''.join(order)
            child_order = order[::-1]
            with self.subTest(root_order=order, child_order=child_order):
                clip = self.read(order, child_order)
                self.assertEqual([j.name for j in clip.joints], ['Root', 'Child'])
                self.assertEqual([j.parent for j in clip.joints], [None, 0])
                self.assertEqual(clip.joints[0].channels,
                                 ('Xposition', 'Yposition', 'Zposition') + tuple(a + 'rotation' for a in order))
                self.assertEqual(clip.joints[1].channels, tuple(a + 'rotation' for a in child_order))
                self.assertAlmostEqual(clip.frame_time, .125)
                np.testing.assert_allclose(clip.times, [0, .125], atol=1e-15, rtol=0)
                np.testing.assert_allclose(clip.translations[0, 0], self.basis @ np.array([1.2, -2.5, 3.4]), atol=1e-12, rtol=0)
                np.testing.assert_allclose(clip.translations[1, 0], self.basis @ np.array([2.2, -1.5, .4]), atol=1e-12, rtol=0)
                np.testing.assert_allclose(clip.translations[:, 1], 0, atol=0, rtol=0)
                np.testing.assert_allclose(clip.joints[0].offset, self.basis @ [.1, .2, -.3], atol=1e-12, rtol=0)
                np.testing.assert_allclose(clip.joints[1].offset, self.basis @ [0, .4, 0], atol=1e-12, rtol=0)
                for joint, axes, angles in ((0, order, (31, -47, 62)),
                                            (1, child_order, (23, -37, 51))):
                    expected = self.basis @ expected_rotation(axes, angles) @ self.basis.T
                    np.testing.assert_allclose(qmatrix(clip.rotations[0, joint]), expected, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(qmatrix(clip.rotations[1, joint]),
                                               self.basis @ expected_rotation(axes, (11, 29, -43) if joint == 0 else (-19, 41, 67)) @ self.basis.T,
                                               atol=1e-12, rtol=0)

    def test_reordering_channels_with_values_changes_rotation(self):
        # Keep each named axis at the same angle; only the multiplication order changes.
        original = self.read('XYZ', 'ZXY', root_angles=(31, -47, 62))
        reordered = self.read('XZY', 'ZXY', root_angles=(31, 62, -47))
        expected_original = self.basis @ expected_rotation('XYZ', (31, -47, 62)) @ self.basis.T
        expected_reordered = self.basis @ expected_rotation('XZY', (31, 62, -47)) @ self.basis.T
        np.testing.assert_allclose(qmatrix(original.rotations[0, 0]), expected_original, atol=1e-12, rtol=0)
        np.testing.assert_allclose(qmatrix(reordered.rotations[0, 0]), expected_reordered, atol=1e-12, rtol=0)
        self.assertGreater(np.max(np.abs(expected_original - expected_reordered)), .1)
        self.assertGreater(np.max(np.abs(qmatrix(original.rotations[0, 0]) - qmatrix(reordered.rotations[0, 0]))), .1)


if __name__ == '__main__':
    unittest.main()
