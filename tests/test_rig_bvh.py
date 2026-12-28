import math
import sys
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_bvh import read_bvh
from rig_errors import RigError
from rig_math import qmatrix


BVH = b'''HIERARCHY
ROOT Hip
{
 OFFSET 0 100 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Knee
 {
  OFFSET 0 -40 0
  CHANNELS 3 Xrotation Yrotation Zrotation
  End Site
  {
   OFFSET 0 -35 0
  }
 }
}
MOTION
Frames: 2
Frame Time: 0.008333333333333333
10 20 30 30 40 50 10 20 30
11 21 31 -179 0 0 0 0 0
'''


def rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return {'X': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            'Y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            'Z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


class BvhTests(unittest.TestCase):
    def read(self, data=BVH, **kwargs):
        return read_bvh(data, source_unit='cm', source_basis=kwargs.pop('source_basis', np.eye(3)), **kwargs)

    def test_hierarchy_motion_and_basis(self):
        basis = rotation('Y', 90)
        clip = self.read(source_basis=basis)
        self.assertEqual([j.name for j in clip.joints], ['Hip', 'Knee'])
        self.assertEqual([j.parent for j in clip.joints], [None, 0])
        self.assertEqual(clip.joints[0].channels[-3:], ('Zrotation', 'Xrotation', 'Yrotation'))
        self.assertEqual(clip.joints[1].channels, ('Xrotation', 'Yrotation', 'Zrotation'))
        np.testing.assert_allclose(clip.joints[0].offset, basis @ [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(clip.joints[1].end_sites[0], basis @ [0, -.35, 0], atol=1e-12)
        np.testing.assert_allclose(clip.translations[0, 0], basis @ [.1, .2, .3], atol=1e-12)
        for joint, angles, order in [(0, [30, 40, 50], 'ZXY'), (1, [10, 20, 30], 'XYZ')]:
            expected = np.eye(3)
            for axis, angle in zip(order, angles):
                expected = expected @ rotation(axis, angle)
            np.testing.assert_allclose(qmatrix(clip.rotations[0, joint]), basis @ expected @ basis.T, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(clip.rotations, axis=2), 1, atol=1e-12)
        self.assertAlmostEqual(clip.frame_time, 1 / 120)
        np.testing.assert_allclose(clip.times, [0, 1 / 120])

    def test_rejects_invalid_input(self):
        cases = [BVH.replace(b'Xrotation Yrotation Zrotation', b'Xrotation Xrotation Zrotation'),
                 BVH.replace(b'10 20 30 30 40 50 10 20 30', b'10 20'),
                 BVH + b'1 2 3\n', BVH.replace(b'Frames: 2', b'Frames: 1'),
                 BVH.replace(b'Frames: 2', b'Frames: 3'),
                 BVH.replace(b'Frame Time: 0.008333333333333333', b'Frame Time: nan'),
                 BVH.replace(b'10 20 30 30 40 50 10 20 30', b'nan 20 30 30 40 50 10 20 30'),
                 BVH.replace(b'HIERARCHY', b'BROKEN'), BVH + b'\xff']
        for data in cases:
            with self.subTest(data=data), self.assertRaises(RigError):
                self.read(data)
        with self.assertRaises(RigError):
            self.read(source_basis=np.diag([1, 1, -1]))

    def test_resource_limits_precede_motion_allocation(self):
        for constant, limit in [('MAX_BYTES', len(BVH)-1), ('MAX_DEPTH', 1),
                                ('MAX_JOINTS', 1), ('MAX_FRAMES', 1), ('MAX_SAMPLES', 17)]:
            with self.subTest(constant=constant), patch('rig_bvh.' + constant, limit), \
                    patch('rig_bvh.np.zeros', side_effect=AssertionError('allocated motion')):
                with self.assertRaises(RigError):
                    self.read()

    def test_surplus_motion_is_rejected_without_materializing_it(self):
        header = (b'HIERARCHY ROOT R { OFFSET 0 0 0 CHANNELS 1 Xposition }\n'
                  b'MOTION\nFrames: 1\nFrame Time: 1\n')
        for motion in (b'0 ' + b'10 ' * 500_000, b'0\n' + b'1\n' * 500_000):
            data = header + motion
            with self.subTest(kind='fields' if motion.startswith(b'0 ') else 'rows'), \
                    patch('rig_bvh.MAX_SAMPLES', 7), \
                    patch('rig_bvh.np.zeros', side_effect=AssertionError('allocated motion')):
                tracemalloc.start()
                try:
                    with self.assertRaises(RigError) as error:
                        self.read(data)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertEqual(error.exception.report['code'], 'BVH_MOTION')
                self.assertLess(peak, len(data) * 3 + 500_000)

    def test_end_site_limit_is_shared_across_hierarchy(self):
        site = b'End Site { OFFSET 0 0 0 } '
        root = b'HIERARCHY ROOT R { OFFSET 0 0 0 CHANNELS 1 Xposition '
        child = b'JOINT C { OFFSET 0 0 0 CHANNELS 0 ' + site + b'} '
        motion = b'}\nMOTION\nFrames: 1\nFrame Time: 1\n0\n'
        with patch('rig_bvh.MAX_END_SITES', 2):
            for hierarchy in (site * 2, site + child):
                with self.subTest(hierarchy=hierarchy):
                    clip = self.read(root + hierarchy + motion)
                    self.assertEqual(sum(len(j.end_sites) for j in clip.joints), 2)
                    # An invalid offset proves the limit is checked before parsing it.
                    with self.assertRaises(RigError) as error:
                        self.read(root + hierarchy + b'End Site { OFFSET bad 0 0 } ' + motion)
                    self.assertEqual(error.exception.report['code'], 'BVH_LIMIT')

    def test_cr_only_file_matches_lf_motion(self):
        expected = self.read()
        clip = self.read(BVH.replace(b'\n', b'\r'))
        self.assertEqual(clip.joints, expected.joints)
        np.testing.assert_array_equal(clip.times, expected.times)
        np.testing.assert_array_equal(clip.translations, expected.translations)
        np.testing.assert_array_equal(clip.rotations, expected.rotations)

    def test_motion_line_endings_and_trailing_whitespace(self):
        clip = self.read(BVH.replace(b'\n', b'\r\n') + b' \t\r\n\n')
        self.assertEqual(len(clip.times), 2)
        clip = self.read(BVH.replace(b'10 20 30\n11', b'10 20 30\r11'))
        self.assertEqual(len(clip.times), 2)

    def test_actual_excessive_nesting(self):
        child = b'JOINT J%d { OFFSET 0 1 0 CHANNELS 1 Xrotation '
        hierarchy = b'HIERARCHY ROOT R { OFFSET 0 0 0 CHANNELS 1 Xrotation '
        hierarchy += b''.join(child % i for i in range(32)) + b'}' * 33
        with self.assertRaises(RigError):
            self.read(hierarchy + b'\nMOTION\nFrames: 1\nFrame Time: 1\n' + b'0 ' * 33)

    def test_inch_conversion(self):
        clip = read_bvh(BVH, source_unit='inch', source_basis=np.eye(3))
        np.testing.assert_allclose(clip.translations[0, 0], np.array([10, 20, 30]) * .0254)
        np.testing.assert_allclose(clip.joints[1].end_sites[0], [0, -35 * .0254, 0])

    def test_hemisphere_continuity(self):
        data = BVH.replace(b'30 40 50 10 20 30', b'179 0 0 10 20 30')
        clip = self.read(data)
        self.assertGreaterEqual(np.dot(clip.rotations[0, 0], clip.rotations[1, 0]), 0)


if __name__ == '__main__':
    unittest.main()
