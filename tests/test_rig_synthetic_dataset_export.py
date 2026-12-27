"""Deterministic camera-space rasterization and visible annotation tests."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_math
from synthetic_dataset_export import rasterize, MAX_PIXELS, MAX_TRIANGLES


class RasterTests(unittest.TestCase):
    def setUp(self):
        self.world = np.eye(4)
        # 90 degree square perspective, near=1, far=20.
        self.projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                    [0, 0, -21/19, -40/19], [0, 0, -1, 0]])

    def triangle(self, vertices, instance=1, semantic=2):
        return dict(vertices=vertices, instance_id=instance, semantic_id=semantic)

    def render(self, triangles, **kwargs):
        return rasterize(triangles, self.world, self.projection, 8, 8, 1, **kwargs)

    def test_plane_depth_and_mask_boxes(self):
        triangles = [self.triangle([[-1, -1, -2], [1, -1, -2], [1, 1, -2]]),
                     self.triangle([[-1, -1, -2], [1, 1, -2], [-1, 1, -2]])]
        out = self.render(triangles)
        mask = out['instance'] == 1
        self.assertEqual(mask.sum(), 16)
        np.testing.assert_allclose(out['depth'][mask], 2, atol=1e-3)
        self.assertTrue((out['depth'][~mask] == 0).all())
        self.assertTrue((out['semantic'][mask] == 2).all())
        y, x = np.where(mask)
        self.assertEqual(out['boxes'][1], [int(x.min()), int(y.min()), int(x.max()-x.min()+1), int(y.max()-y.min()+1)])
        self.assertEqual(out['boxes'][1], [2, 2, 4, 4])
        self.assertEqual(camera3d_math.project([-1, 1, -2], self.world, self.projection, 8, 8)['pixel'], [2, 2])

    def test_occlusion_order_ties_and_hidden_labels(self):
        shape = [[-1, -1, -2], [1, -1, -2], [0, 1, -2]]
        near = self.triangle(shape, 3, 4)
        far = self.triangle((np.array(shape)*2).tolist(), 7, 8)
        tied = self.triangle(shape, 2, 9)
        for scene in ([near, far], [far, near]):
            out = self.render(scene)
            self.assertEqual(set(out['boxes']), {3})
            self.assertEqual(set(np.unique(out['instance'])), {0, 3})
        for scene in ([near, tied], [tied, near]):
            out = self.render(scene)
            self.assertEqual(set(out['boxes']), {2})
            self.assertTrue((out['semantic'][out['instance'] == 2] == 9).all())

    def test_shared_diagonal_has_no_cracks_and_uses_smaller_id(self):
        a, b = [-1.5, 1.5, -2], [1.5, -1.5, -2]
        triangles = [self.triangle([b, [-1.5, -1.5, -2], a], 7),
                     self.triangle([b, [1.5, 1.5, -2], a], 3)]
        for scene in (triangles, triangles[::-1]):
            out = self.render(scene)
            self.assertTrue((out['instance'][1:7, 1:7] != 0).all())
            np.testing.assert_array_equal(out['instance'][range(1, 7), range(1, 7)], 3)

    def test_far_plane_inclusive_clipping(self):
        self.projection[2, 2], self.projection[2, 3] = -5/3, -8/3
        on = self.triangle([[-2, -2, -4], [2, -2, -4], [0, 2, -4]])
        out = self.render([on])
        self.assertGreater(np.count_nonzero(out['instance']), 0)
        np.testing.assert_allclose(out['depth'][out['instance'] != 0], 4)
        across = self.triangle([[-2, -2, -3], [2, -2, -5], [0, 2, -3]])
        out = self.render([across])
        depths = out['depth'][out['instance'] != 0]
        self.assertGreater(len(depths), 0)
        self.assertTrue((depths <= 4 + 1e-12).all())
        beyond = self.triangle([[-2, -2, -4.01], [2, -2, -4.01], [0, 2, -4.01]])
        self.assertFalse(self.render([beyond])['instance'].any())

    def test_near_clipping_and_perspective_depth(self):
        tri = self.triangle([[-.5, -.5, -.5], [2, -2, -4], [0, 2, -4]])
        out = self.render([tri])
        mask = out['instance'] == 1
        self.assertGreater(mask.sum(), 0)
        self.assertTrue((out['depth'][mask] >= 1).all())
        # Ray-plane intersection independently checks the perspective interpolation.
        vertices = np.array(tri['vertices'])
        normal = np.cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
        for y, x in zip(*np.where(mask)):
            ray = np.array([(x+.5)/4-1, 1-(y+.5)/4, -1])
            expected = np.dot(normal, vertices[0])/np.dot(normal, ray)
            self.assertAlmostEqual(out['depth'][y, x], expected, places=5)
        y, x = np.where(mask)
        self.assertEqual(out['boxes'][1], [int(x.min()), int(y.min()), int(x.max()-x.min()+1), int(y.max()-y.min()+1)])

    def test_limits_and_validation(self):
        tri = self.triangle([[0, 0, -2], [1, 0, -2], [0, 1, -2]])
        with self.assertRaises(ValueError):
            rasterize([], self.world, self.projection, MAX_PIXELS+1, 1, 1)
        with self.assertRaises(ValueError):
            self.render([tri] * (MAX_TRIANGLES+1))
        with self.assertRaises(ValueError):
            self.render([tri, dict(tri, semantic_id=3)])
        with self.assertRaises(ValueError):
            self.render([dict(tri, instance_id=0)])
        with patch('synthetic_dataset_export.MAX_PIXEL_WORK', 1):
            with self.assertRaisesRegex(ValueError, 'pixel work'):
                self.render([tri])


if __name__ == '__main__':
    unittest.main()
