"""Sampled loop blending and measured seam behavior."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_sprite_loop_bake import blend_sampled_cycles


class SampledLoopTests(unittest.TestCase):
    def setUp(self):
        self.q = np.tile([0., 0., 0., 1.], (5, 1, 1))
        self.v = np.zeros((5, 2, 3))

    def blend(self, pq, pv, fq, fv, **kw):
        return blend_sampled_cycles(pq, pv, fq, fv, blend_window_frames=3,
                                    rotation_threshold_rad=kw.get('rot', .01),
                                    position_threshold=kw.get('pos', .01))

    def test_drift_window_and_failure_report(self):
        final = self.v.copy(); final[:, 0, 0] = [0., 1., 2., 3., 4.]
        pre = final.copy(); pre[-3:, 0, 0] = [2., 1., .25]
        out = self.blend(self.q, pre, self.q, final)
        np.testing.assert_array_equal(out.positions[:2], final[:2])
        self.assertEqual(out.positions.shape, final.shape)
        self.assertEqual(out.positions[-2, 0, 0], 2.)
        self.assertEqual(out.positions[-1, 0, 0], .25)
        self.assertAlmostEqual(out.position_error, .25)
        self.assertEqual(out.rotation_error_rad, 0.)
        self.assertFalse(out.passed)
        self.assertTrue(self.blend(self.q, pre, self.q, final, pos=.25).passed)

    def test_antipodal_and_rotation_error(self):
        pre = -self.q
        out = self.blend(pre, self.v, self.q, self.v)
        self.assertEqual(out.rotation_error_rad, 0.)
        self.assertTrue(out.passed)
        q = self.q.copy(); q[-1, 0] = [0., 0., math.sin(.1), math.cos(.1)]
        out = self.blend(q, self.v, self.q, self.v)
        self.assertAlmostEqual(out.rotation_error_rad, .2)
        self.assertFalse(out.passed)

    def test_interpolated_rotation_uses_short_arc(self):
        pre = self.q.copy()
        pre[-2, 0] = [0., 0., -math.sin(math.pi / 4), -math.cos(math.pi / 4)]
        out = self.blend(pre, self.v, self.q, self.v)
        np.testing.assert_allclose(out.rotations[-2, 0],
                                   [0., 0., math.sin(math.pi / 8), math.cos(math.pi / 8)], atol=1e-12)
        np.testing.assert_array_equal(out.rotations[:3], self.q[:3])

    def test_final_rotation_copies_target_exactly_on_short_arc(self):
        target = np.array([.001, 0., 0., math.sqrt(1. - .001**2)])
        tail = np.array([.02, 0., 0., math.sqrt(1. - .02**2)])
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                final = self.q.copy()
                final[0, 0] = target
                final[-1, 0] = sign * tail
                pre = self.q.copy()
                pre[-1, 0] = target
                out = self.blend(pre, self.v, final, self.v, rot=0., pos=0.)
                np.testing.assert_array_equal(out.rotations[-1, 0], sign * target)
                self.assertEqual(out.rotation_error_rad, 0.)
                self.assertTrue(out.passed)

    def test_periodic_and_repeat_without_mutation(self):
        q = self.q.copy(); v = self.v.copy(); v[1:4, 0, 1] = [.1, .3, .1]
        before_q, before_v = q.copy(), v.copy()
        a = self.blend(q, v, q, v); b = self.blend(q, v, q, v)
        np.testing.assert_array_equal(a.positions, v)
        np.testing.assert_array_equal(a.rotations, q)
        np.testing.assert_array_equal(a.positions, b.positions)
        np.testing.assert_array_equal(a.rotations, b.rotations)
        np.testing.assert_array_equal(q, before_q); np.testing.assert_array_equal(v, before_v)
        self.assertTrue(a.passed)

    def test_zero_threshold_rejects_rounded_endpoints(self):
        q = self.q[:3]
        for dtype in (np.int64, np.uint64):
            pre = np.zeros((3, 1, 3), dtype=dtype)
            final = pre.copy()
            pre[-1, 0, 0] = final[0, 0, 0] = 2**53
            for samples, index in ((final, 0), (pre, -1)):
                with self.subTest(dtype=dtype, index=index):
                    samples[index, 0, 0] = 2**53 + 1
                    with self.assertRaises(ValueError):
                        blend_sampled_cycles(q, pre, q, final, blend_window_frames=2,
                                             rotation_threshold_rad=0., position_threshold=0.)
                    samples[index, 0, 0] = 2**53

    def test_exact_large_integer_and_mixed_sequence(self):
        final = self.v.tolist()
        final[0][0][0] = 2**53 + 2
        out = self.blend(self.q, self.v, self.q, final)
        self.assertEqual(int(out.positions[0, 0, 0]), 2**53 + 2)
        final[0][0][0] = 2**53 + 1
        with self.assertRaises(ValueError):
            self.blend(self.q, self.v, self.q, final)

    def test_rejects_lossy_rotation_conversion(self):
        q = self.q.astype(np.complex128)
        q[0, 0, 0] = 1j
        with self.assertRaises(ValueError):
            self.blend(self.q, self.v, q, self.v)

    def test_invalid_layouts_and_options(self):
        cases = [(self.q[:1], self.v[:1], self.q[:1], self.v[:1]),
                 (self.q[:-1], self.v, self.q, self.v),
                 (self.q, self.v[:, :1], self.q, self.v),
                 (self.q[:, :, :3], self.v, self.q, self.v),
                 (self.q * 0, self.v, self.q, self.v)]
        for args in cases:
            with self.subTest(shapes=[x.shape for x in args]), self.assertRaises(ValueError):
                self.blend(*args)
        for window in (0, 1, 6, True):
            with self.subTest(window=window), self.assertRaises(ValueError):
                blend_sampled_cycles(self.q, self.v, self.q, self.v, blend_window_frames=window,
                                     rotation_threshold_rad=.01, position_threshold=.01)
        with self.assertRaises(ValueError):
            self.blend(self.q, self.v, self.q, self.v, pos=float('nan'))


if __name__ == '__main__':
    unittest.main()
