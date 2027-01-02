"""Round-trip and rejection coverage for the bounded BVH motion writer."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_bvh import read_bvh
from rig_bvh_writer import write_bvh
from rig_errors import RigError


def axis_rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    if axis == 'X':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'Y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def world_transforms(motion):
    """Independent column-vector hierarchy evaluation from motion values."""
    worlds = []
    for frame in range(len(motion.times)):
        current = []
        for index, joint in enumerate(motion.joints):
            local = np.eye(4)
            local[:3, :3] = quaternion_matrix(motion.rotations[frame, index])
            local[:3, 3] = np.asarray(joint.offset) + motion.translations[frame, index]
            current.append(local if joint.parent is None else current[joint.parent] @ local)
        worlds.append(current)
    return worlds


def quaternion_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rotation_error(a, b):
    relative = a[:3, :3].T @ b[:3, :3]
    return math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))


def fixture():
    # Nonidentity proper source-to-canonical basis, centimeter source units,
    # mixed Euler orders, a wrap crossing, and a near-gimbal root pose.
    basis = axis_rotation('Y', 90)
    source = '''HIERARCHY
ROOT Root
{
 OFFSET 10 20 -30
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Child
 {
  OFFSET 0 40 0
  CHANNELS 3 Xrotation Yrotation Zrotation
  End Site { OFFSET 0 10 0 }
 }
}
MOTION
Frames: 4
Frame Time: 0.125
120 -250 340 178 89.999 -177 23 -37 51
220 -150 40 181 90 -179 -19 41 67
50 20 -10 183 90.001 -181 31 -47 62
0 0 0 -179 89.999 179 11 29 -43
'''.encode('ascii')
    return source, basis


class BvhWriterTests(unittest.TestCase):
    def read(self, data, basis):
        return read_bvh(data, source_unit='cm', source_basis=basis)

    def test_round_trip_world_transforms_and_deterministic_bytes(self):
        source, basis = fixture()
        original = self.read(source, basis)
        encoded = write_bvh(original, source_unit='cm', source_basis=basis)
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(encoded, write_bvh(original, source_unit='cm', source_basis=basis))
        self.assertTrue(encoded.isascii())
        decoded = self.read(encoded, basis)
        self.assertEqual([joint.channels for joint in decoded.joints],
                         [joint.channels for joint in original.joints])
        self.assertEqual([joint.name for joint in decoded.joints], ['Root', 'Child'])
        expected_world = world_transforms(original)
        actual_world = world_transforms(decoded)
        for frame in range(len(original.times)):
            for joint in range(len(original.joints)):
                with self.subTest(frame=frame, joint=joint):
                    np.testing.assert_allclose(actual_world[frame][joint][:3, 3],
                                               expected_world[frame][joint][:3, 3], atol=1e-4, rtol=0)
                    self.assertLessEqual(rotation_error(actual_world[frame][joint],
                                                        expected_world[frame][joint]), 1e-4)

    def test_rejects_motion_that_channels_cannot_represent(self):
        motion = self.read(*fixture())
        # Child declares rotation channels only, so its added canonical
        # translation has no source channel that can carry it.
        from dataclasses import replace
        translations = motion.translations.copy()
        translations[0, 1, 0] += 1
        with self.assertRaises(RigError):
            write_bvh(replace(motion, translations=translations), source_unit='cm',
                      source_basis=axis_rotation('Y', 90))

    def test_rejects_nonuniform_timing_and_malformed_hierarchy(self):
        from dataclasses import replace
        motion = self.read(*fixture())
        nonuniform = replace(motion, times=np.array([0., .125, .251, .375]))
        with self.assertRaises(RigError):
            write_bvh(nonuniform, source_unit='cm', source_basis=axis_rotation('Y', 90))
        broken = replace(motion, joints=(replace(motion.joints[0], parent=1),) + motion.joints[1:])
        with self.assertRaises(RigError):
            write_bvh(broken, source_unit='cm', source_basis=axis_rotation('Y', 90))

    def test_rejects_joint_indices_that_are_not_hierarchy_preorder(self):
        from dataclasses import replace
        source = (b'HIERARCHY\nROOT Root\n{\n OFFSET 0 0 0\n CHANNELS 3 Xrotation Yrotation Zrotation\n'
                  b' JOINT A\n {\n  OFFSET 0 1 0\n  CHANNELS 3 Xrotation Yrotation Zrotation\n'
                  b'  JOINT C\n  {\n   OFFSET 0 1 0\n   CHANNELS 3 Xrotation Yrotation Zrotation\n  }\n }\n'
                  b' JOINT B\n {\n  OFFSET 1 0 0\n  CHANNELS 3 Xrotation Yrotation Zrotation\n }\n}\n'
                  b'MOTION\nFrames: 1\nFrame Time: 0.1\n0 0 0 10 0 0 0 20 0 0 30 0\n')
        preorder_motion = read_bvh(source, source_unit='cm', source_basis=np.eye(3))
        order = (0, 1, 3, 2)  # Root, A, B, C: B's subtree breaks preorder.
        joints = tuple(replace(preorder_motion.joints[i],
                               parent=(None if i == 0 else order.index(preorder_motion.joints[i].parent)))
                       for i in order)
        motion = replace(preorder_motion, joints=joints,
                         translations=preorder_motion.translations[:, order],
                         rotations=preorder_motion.rotations[:, order])
        self.assertEqual([joint.parent for joint in motion.joints], [None, 0, 0, 1])
        with self.assertRaises(RigError):
            write_bvh(motion, source_unit='cm', source_basis=np.eye(3))

    def test_limits_fail_cleanly_before_returning_bytes(self):
        from unittest.mock import patch
        motion = self.read(*fixture())
        with patch('rig_bvh_writer.MAX_BYTES', 8):
            with self.assertRaises(RigError):
                write_bvh(motion, source_unit='cm', source_basis=axis_rotation('Y', 90))

    def test_non_ascii_joint_name_uses_bvh_ascii_error(self):
        from dataclasses import replace
        motion = self.read(*fixture())
        joints = (replace(motion.joints[0], name='Røot'),) + motion.joints[1:]
        with self.assertRaises(RigError) as caught:
            write_bvh(replace(motion, joints=joints), source_unit='cm',
                      source_basis=axis_rotation('Y', 90))
        self.assertEqual(caught.exception.report['code'], 'BVH_ASCII')

    def test_hierarchy_header_lines_count_toward_output_limit(self):
        from unittest.mock import patch
        motion = self.read(*fixture())
        complete = write_bvh(motion, source_unit='cm', source_basis=axis_rotation('Y', 90))
        with patch('rig_bvh_writer.MAX_BYTES', len(complete) - 1):
            with self.assertRaises(RigError) as caught:
                write_bvh(motion, source_unit='cm', source_basis=axis_rotation('Y', 90))
        self.assertEqual(caught.exception.report['code'], 'BVH_LIMIT')

    def test_partial_rotation_channels_are_supported_or_rejected_cleanly(self):
        source = (b'HIERARCHY ROOT R { OFFSET 0 0 0 CHANNELS 2 Xrotation Zrotation }\n'
                  b'MOTION\nFrames: 2\nFrame Time: 0.1\n10 20\n30 -40\n')
        motion = self.read(source, np.eye(3))
        encoded = write_bvh(motion, source_unit='cm', source_basis=np.eye(3))
        decoded = self.read(encoded, np.eye(3))
        np.testing.assert_allclose(decoded.rotations, motion.rotations, atol=1e-12, rtol=0)

        from dataclasses import replace
        from rig_math import axis_angle
        unrepresentable = replace(motion, rotations=np.array([[axis_angle([0, 1, 0], .2)],
                                                               [axis_angle([0, 1, 0], .3)]]))
        with self.assertRaises(RigError):
            write_bvh(unrepresentable, source_unit='cm', source_basis=np.eye(3))


if __name__ == '__main__':
    unittest.main()
