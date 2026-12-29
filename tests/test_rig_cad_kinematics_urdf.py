import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cad_kinematics_urdf as urdf


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform(xyz, rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr, xyz[0]],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr, xyz[1]],
            [-sp, cp*sr, cp*cr, xyz[2]], [0, 0, 0, 1]]


class ConversionTest(unittest.TestCase):
    def assert_matrix(self, a, b):
        for row, expected in zip(a, b):
            for x, y in zip(row, expected):
                self.assertAlmostEqual(x, y, delta=1e-4)

    def test_mapping_and_chain(self):
        joints = [
            ('revolute', (1, 2, 3), (.2, -.4, .7), (1, 2, 3), (-1.5, 2.)),
            ('prismatic', (.3, -.1, .2), (-.6, math.pi/2-1e-9, .8), (-2, 1, 4), (-.2, .9)),
            ('continuous', (0, 1, 0), (.7, -math.pi/2, -1.2), (0, 1, 0), None),
            ('fixed', (0, 0, .4), (math.pi, 0, 0), None, None),
        ]
        basis = [[0, -1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
        inverse = [list(row) for row in zip(*basis)]
        original = converted = restored = transform((0, 0, 0), (0, 0, 0))
        for kind, xyz, rpy, axis, limits in joints:
            c = urdf.to_canonical(kind, xyz, rpy, axis, limits)
            u = urdf.to_urdf(kind, c['translation'], c['rotation'], c['axis'], c['limits'])
            self.assertEqual(c['limits'], limits)
            self.assertEqual(u['limits'], limits)
            if axis:
                sign = -1 if kind in ('revolute', 'continuous') else 1
                self.assertEqual(tuple(c['axis']), (-sign*axis[1], sign*axis[2], sign*axis[0]))
                self.assertEqual(tuple(u['axis']), axis)
            original = mul(original, transform(xyz, rpy))
            restored = mul(restored, transform(u['xyz'], u['rpy']))
            # Independently turn quaternion into a matrix.
            x, y, z, w = c['rotation']
            q = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), c['translation'][0]],
                 [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), c['translation'][1]],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), c['translation'][2]], [0,0,0,1]]
            converted = mul(converted, q)
            self.assert_matrix(restored, original)
            self.assert_matrix(converted, mul(mul(basis, original), inverse))

    def test_handedness_and_actuated_joint(self):
        def mapped(v):
            return urdf.to_canonical('fixed', v, (0, 0, 0))['translation']

        forward, left, up = (mapped(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        cross = (forward[1]*left[2] - forward[2]*left[1],
                 forward[2]*left[0] - forward[0]*left[2],
                 forward[0]*left[1] - forward[1]*left[0])
        self.assertEqual(forward, (0, 0, 1))
        self.assertEqual(left, (-1, 0, 0))
        self.assertEqual(up, (0, 1, 0))
        self.assertEqual(cross, tuple(-v for v in up))
        joint = urdf.to_canonical('revolute', (0, 0, 0), (0, 0, 0), (0, 0, 1), (-2, 2))
        self.assertEqual(joint['axis'], (0, -1, 0))
        # Positive ROS yaw turns forward towards left; canonical -Y does too.
        turn = transform((0, 0, 0), (0, -math.pi/2, 0))
        endpoint = tuple(sum(turn[i][j] * forward[j] for j in range(3)) for i in range(3))
        for actual, expected in zip(endpoint, mapped((0, 1, 0))):
            self.assertAlmostEqual(actual, expected, delta=1e-12)

        slide = urdf.to_canonical('prismatic', (0, 1, 0), (0, 0, 0), (0, 1, 0), (0, 2))
        self.assertEqual(slide['translation'], (-1, 0, 0))
        self.assertEqual(slide['axis'], (-1, 0, 0))
        self.assertEqual(tuple(slide['translation'][i] + slide['axis'][i] for i in range(3)), (-2, 0, 0))
        # A positive source yaw maps forward to left, independently of axis conversion.
        oriented = urdf.to_canonical('fixed', (0, 0, 0), (0, 0, math.pi/2))
        x, y, z, w = oriented['rotation']
        rotated_forward = (2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y))
        for actual, expected in zip(rotated_forward, left):
            self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_near_gimbal_lock_reconstructs_both_poles(self):
        for sign in (-1, 1):
            for cp in (1.2e-12, 5e-9, 2e-8):
                with self.subTest(sign=sign, cp=cp):
                    rpy = (.7, sign * (math.pi/2 - cp), -1.2)
                    c = urdf.to_canonical('fixed', (0, 0, 0), rpy)
                    u = urdf.to_urdf('fixed', c['translation'], c['rotation'])
                    a, b = transform((0, 0, 0), rpy), transform(u['xyz'], u['rpy'])
                    for row_a, row_b in zip(a, b):
                        for actual, expected in zip(row_b, row_a):
                            self.assertAlmostEqual(actual, expected, delta=1e-7)

    def test_invalid(self):
        for kind, axis, limits in [('revolute', (0,0,0), (0,1)), ('prismatic', (1,0,0), (2,1)),
                                   ('continuous', (1,0,0), (0,1)), ('unknown', (1,0,0), None)]:
            with self.subTest(kind=kind, axis=axis, limits=limits), self.assertRaises(ValueError):
                urdf.to_canonical(kind, (0,0,0), (0,0,0), axis, limits)

    def test_singular_orientations_and_validation(self):
        for pitch in (math.pi/2, -math.pi/2, math.pi/2 - 1e-7, -math.pi/2 + 1e-7):
            with self.subTest(pitch=pitch):
                c = urdf.to_canonical('fixed', (0, 0, 0), (.7, pitch, -1.2))
                u = urdf.to_urdf('fixed', c['translation'], c['rotation'])
                self.assert_matrix(transform((0, 0, 0), (.7, pitch, -1.2)), transform(u['xyz'], u['rpy']))
        for rotation in ((0, 0, 0, 0), (float('nan'), 0, 0, 1)):
            with self.assertRaises(ValueError):
                urdf.to_urdf('fixed', (0, 0, 0), rotation)
        with self.assertRaises(ValueError):
            urdf.to_urdf('prismatic', (0, 0, 0), (0, 0, 0, 1), (1, 0, 0), (1, -1))
