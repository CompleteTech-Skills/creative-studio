"""Deterministic camera-space rasterization and visible annotation tests."""
import json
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
        self.near, self.far = 1, 20
        # 90 degree square perspective, near=1, far=20.
        self.projection = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                    [0, 0, -21/19, -40/19], [0, 0, -1, 0]])

    def triangle(self, vertices, instance=1, semantic=2):
        return dict(vertices=vertices, instance_id=instance, semantic_id=semantic)

    def render(self, triangles, **kwargs):
        return rasterize(triangles, self.world, self.projection, 8, 8, self.near, self.far, **kwargs)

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

    def test_rounded_shared_edge_and_adjacent_rays(self):
        for end_z, size in [(-5, 9), (-7, 9), (-7, 363)]:
            mid = size // 2
            for shift, expected in [(0, 3), (-2**-52, 7), (2**-52, 3)]:
                a, b = [-1 + shift, -2, -5], [1 + shift, 2, end_z]
                faces = [self.triangle([a, b, [-2, 0, -5]], 3, 4),
                         self.triangle([b, a, [2, 0, -5]], 7, 8)]
                for scene in (faces, faces[::-1]):
                    with self.subTest(size=size, end_z=end_z, shift=shift, first=scene[0]['instance_id']):
                        out = rasterize(scene, self.world, self.projection, size, size, 1, 20)
                        self.assertEqual(out['instance'][mid, mid], expected)
                        self.assertEqual(out['semantic'][mid, mid], expected + 1)
                        if shift == 0:
                            self.assertEqual(out['depth'][mid, mid], (5 - end_z) / 2)

    def test_overlapping_sloping_planes(self):
        small = self.triangle([[-1, -1, -2], [-1, 1, -2], [1, 0, -4]], 3)
        # Moving just the tip one float closer changes the surface even
        # when the rounded output depth at the sample is unchanged.
        for tip, expected in [(-4, 3), (np.nextafter(-4., 0.), 7)]:
            large = self.triangle([[-1, -3, -2], [-1, 3, -2], [1, 0, tip]], 7)
            for scene in ([small, large], [large, small]):
                with self.subTest(tip=tip, first=scene[0]['instance_id']):
                    out = self.render(scene)
                    self.assertEqual(out['instance'][4, 3], expected)
                    self.assertEqual(out['depth'][4, 3], 8/3)

    def test_translated_coplanar_ties(self):
        # Both faces lie on z = -4 - x. Also exchange X and Y to test
        # translation along the other image axis.
        for axis in (0, 1):
            self.world[:3, 3] = 0
            self.world[axis, 3] = .1
            order = [axis, 1-axis, 2]
            small = np.array([[-1, -1, -3], [-1, 1, -3], [1, 0, -5]])
            large = np.array([[-2, -1, -2], [-2, 1, -2], [2, 0, -6]])
            faces = [self.triangle(small[:, order], 7), self.triangle(large[:, order], 3)]
            for scene in (faces, faces[::-1]):
                with self.subTest(axis=axis, first=scene[0]['instance_id']):
                    out = rasterize(scene, self.world, self.projection, 9, 9, 1, 20)
                    self.assertEqual(out['instance'][4, 4], 3)
                    self.assertEqual(out['depth'][4, 4], 4.1)

    def test_coplanar_ties_at_rounded_clipping_boundaries(self):
        # Both faces lie on z = -depth - x. Only the larger face has
        # vertices at the rounded world coordinate of a clipping plane.
        for depth in (2, 19):
            for shift, large_id, small_id in ((2**-54, 7, 3), (-2**-54, 3, 7)):
                self.world[2, 3] = shift
                large = self.triangle([[-1, -1, 1-depth], [-1, 1, 1-depth],
                                       [1, 0, -1-depth]], large_id)
                small = self.triangle([[-.5, -1, .5-depth], [-.5, 1, .5-depth],
                                       [.5, 0, -.5-depth]], small_id)
                for scene in ([large, small], [small, large]):
                    with self.subTest(depth=depth, shift=shift, first=scene[0]['instance_id']):
                        out = rasterize(scene, self.world, self.projection, 9, 9, 1, 20)
                        self.assertEqual(out['instance'][4, 4], 3)
                        self.assertEqual(out['depth'][4, 4], depth)

    def test_shared_edge_depth_ignores_third_vertex(self):
        a = [-1.5, 1.5, -3]
        for b in ([1.5, -1.5, -3], [2, -2, -4]):
            with self.subTest(endpoint=b):
                lower = self.triangle([a, b, [-1.5, -1.5, -3]], 3, 4)
                third = [2, 2, -4] if b[2] == -3 else [1.3, 2, -4]
                upper = self.triangle([b, a, third], 7, 8)

                depths = self.render([lower])['depth'].diagonal()[2:6]
                np.testing.assert_array_equal(self.render([upper])['depth'].diagonal()[2:6], depths)
                if b[2] == -3:
                    np.testing.assert_array_equal(depths, 3)
                else:
                    t = (np.arange(4) + .5) / 4
                    np.testing.assert_allclose(depths, 1 / ((1-t)/3 + t/4))
                for scene in ([lower, upper], [upper, lower]):
                    out = self.render(scene)
                    np.testing.assert_array_equal(out['instance'].diagonal()[2:6], 3)
                    np.testing.assert_array_equal(out['semantic'].diagonal()[2:6], 4)

    def test_clipped_edge_is_independent_of_direction(self):
        # The same edge can be traversed in either direction after vertex sorting.
        a, b = [-2.2, 2.2, -.3], [1.5, -1.5, -3]
        lower = self.triangle([a, b, [0, -2, -3]], 3)
        upper = self.triangle([a, b, [2, 2, -3]], 7)
        np.testing.assert_array_equal(self.render([lower])['depth'].diagonal()[2:6],
                                      self.render([upper])['depth'].diagonal()[2:6])
        for scene in ([lower], [upper], [lower, upper], [upper, lower]):
            out = self.render(scene)
            np.testing.assert_array_equal(out['instance'].diagonal()[2:6],
                                          min(t['instance_id'] for t in scene))

    def test_large_translation_preserves_clipping_range(self):
        self.world[2, 3] = 1e15
        for depth in (-.5, .5, 1, 2, 20, 20.5):
            with self.subTest(depth=depth):
                z = self.world[2, 3] - depth
                size = max(1, depth) / 2
                tri = self.triangle([[-size, -size, z], [size, -size, z], [0, size, z]])
                out = self.render([tri])
                mask = out['instance'] != 0
                if self.near <= depth <= self.far:
                    self.assertTrue(mask.any())
                    np.testing.assert_array_equal(out['depth'][mask], depth)
                else:
                    self.assertFalse(mask.any())

    def test_coarse_world_spacing_preserves_actual_depth(self):
        self.world[2, 3] = 1e16
        z = 1e16 - 2
        tri = self.triangle([[-1, -1, z], [1, -1, z], [0, 1, z]])
        # Each noninteger plane rounds to the same world Z as the face.
        # In the last case even the two planes round to the same Z.
        for near, far in ((2.9, 20), (1, 1.9), (1.9, 20), (1, 2.9),
                          (2, np.nextafter(2., 3.))):
            with self.subTest(near=near, far=far):
                self.projection[2, 2:] = [-(far + near) / (far - near),
                                          -2 * far * near / (far - near)]
                out = rasterize([tri], self.world, self.projection, 9, 9, near, far)
                if near <= 2 <= far:
                    self.assertEqual(out['depth'][4, 4], 2)
                else:
                    self.assertFalse(out['instance'].any())

    def test_far_plane_inclusive_clipping(self):
        self.projection[2, 2], self.projection[2, 3] = -5/3, -8/3
        self.far = 4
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

    def test_permuted_triangles_tie_at_constant_and_varying_depths(self):
        import itertools
        for vertices in ([[-1.5, 1.5, -3], [1.5, 1.5, -3], [-1.5, -1.5, -3]],
                         [[-1.5, 1.5, -3], [1.5, 1.5, -4], [-1.5, -1.5, -2]]):
            reference = self.triangle(vertices, 7)
            for permutation in itertools.permutations(vertices):
                other = self.triangle(permutation, 3)
                for scene in ([reference, other], [other, reference]):
                    out = self.render(scene)
                    self.assertEqual(out['instance'][2, 2], 3)
                    self.assertEqual(set(out['boxes']), {3})
            if vertices[0][2] == vertices[1][2]:
                out = self.render([reference])
                self.assertTrue((out['depth'][out['instance'] != 0] == 3).all())

    def test_large_far_distance_is_inclusive_and_bounded(self):
        self.near, self.far = .001, 1e9
        self.projection[2, 2] = -(self.far + self.near) / (self.far - self.near)
        self.projection[2, 3] = -2 * self.far * self.near / (self.far - self.near)
        def at(depth):
            return self.triangle([[-depth/2, -depth/2, -depth],
                                  [depth/2, -depth/2, -depth], [0, depth/2, -depth]])
        on = self.render([at(self.far)])
        self.assertTrue(on['instance'].any())
        self.assertTrue((on['depth'][on['instance'] != 0] == self.far).all())
        self.assertFalse(self.render([at(self.far + 500000)])['instance'].any())
        self.far = 10
        with self.assertRaisesRegex(ValueError, 'match the projection'):
            self.render([])

    def camera_projection(self, near, far):
        examples = Path(__file__).resolve().parents[1] / 'examples/camera3d'
        optics = json.loads((examples / 'optics.json').read_text())
        render = json.loads((examples / 'render.json').read_text())
        optics['projection'].update(near_clip_m=near, far_clip_m=far)
        return camera3d_math.projection_matrix(optics, render)

    def test_projection_rejects_distinguishable_far_plane_mismatch(self):
        near, far = .001, 999_700_000
        projection = self.camera_projection(near, far)
        z = -999_900_000
        tri = self.triangle([[-1, -1, z], [1, -1, z], [0, 1, z]])
        out = rasterize([tri], self.world, projection, 9, 9, near, far)
        self.assertFalse(out['instance'].any())
        with self.assertRaisesRegex(ValueError, 'match the projection'):
            rasterize([tri], self.world, projection, 9, 9, near, 1_000_000_000)

    def test_projection_rejects_one_step_depth_errors(self):
        for column in (2, 3):
            with self.subTest(column=column):
                projection = self.projection.copy()
                projection[2, column] = np.nextafter(projection[2, column], 0.)
                with self.assertRaisesRegex(ValueError, 'match the projection'):
                    rasterize([], self.world, projection, 8, 8, self.near, self.far)

    def test_projection_rejects_ignored_perspective_terms(self):
        for row, column in ((3, 2), (2, 0), (0, 3)):
            with self.subTest(row=row, column=column):
                projection = self.projection.copy()
                projection[row, column] += 1e-13
                with self.assertRaisesRegex(ValueError, 'camera3d perspective'):
                    rasterize([], self.world, projection, 8, 8, self.near, self.far)

    def test_rotated_clipping_planes(self):
        def render_at(vertices, near, far):
            self.projection[2, 2:] = [-(far + near) / (far - near),
                                      -2 * far * near / (far - near)]
            return rasterize([self.triangle(vertices)], self.world, self.projection,
                             9, 9, near, far)

        self.world[:3, :3] = [[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]]
        vertices = [[-5, -2, -2.5], [-1, -2, -5.5], [-3, 2, -4]]
        gap = 3 * np.spacing(5.)
        for near, far in ((5 + gap, 20), (1, 5 - gap)):
            with self.subTest(near=near, far=far):
                self.assertFalse(render_at(vertices, near, far)['instance'].any())

        # Binary fractions make every axial depth exactly 5. Moving the
        # camera by less than one ulp of Z still changes which side wins.
        tilt = 2.0**-30
        self.world[:3, :3] = [[1, 0, tilt], [0, 1, 0], [-tilt, 0, 1]]
        vertices = [[-2, -2, -5 + 2*tilt], [2, -2, -5 - 2*tilt], [0, 2, -5]]
        for near, far, direction in ((5, 20, -1), (1, 5, 1)):
            with self.subTest(near=near, far=far):
                self.world[2, 3] = 0
                on = render_at(vertices, near, far)
                self.assertEqual(on['instance'][4, 4], 1)
                self.assertEqual(on['depth'][4, 4], 5)
                self.world[2, 3] = direction * 2.0**-54
                self.assertFalse(render_at(vertices, near, far)['instance'].any())

    def test_translated_clipping_preserves_small_world_offsets(self):
        # Subtraction in float64 would round both outside depths to the plane.
        for plane, z in ((self.near, 2.0**-56), (self.far, -2.0**-56)):
            with self.subTest(plane=plane):
                self.world[2, 3] = plane
                tri = self.triangle([[-plane, -plane, z], [plane, -plane, z], [0, plane, z]])
                self.assertFalse(self.render([tri])['instance'].any())

    def test_translated_near_plane_rounding(self):
        self.near, self.far = .1, 20
        self.projection[2, 2] = -(self.far + self.near) / (self.far - self.near)
        self.projection[2, 3] = -2 * self.far * self.near / (self.far - self.near)
        def at(z):
            return self.triangle([[-.05, -.05, z], [.05, -.05, z], [0, .05, z]])
        for origin in (1, 10):
            with self.subTest(origin=origin):
                self.world[2, 3] = origin
                z = origin - self.near
                on = self.render([at(z)])
                self.assertTrue(on['instance'].any())
                np.testing.assert_array_equal(on['depth'][on['instance'] != 0], self.near)
                self.assertFalse(self.render([at(np.nextafter(z, origin))])['instance'].any())

    def test_translated_far_plane_along_positive_x(self):
        self.world[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        self.world[0, 3] = 30
        self.near, self.far = .01, .1
        self.projection = self.camera_projection(self.near, self.far)

        def at(x):
            return self.triangle([[x, -.05, -.05], [x, -.05, .05], [x, .05, 0]])

        on = self.render([at(30.1)])
        mask = on['instance'] != 0
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(on['depth'][mask], self.far)
        self.assertFalse(self.render([at(np.nextafter(30.1, np.inf))])['instance'].any())

    def test_limits_and_validation(self):
        tri = self.triangle([[0, 0, -2], [1, 0, -2], [0, 1, -2]])
        with self.assertRaises(ValueError):
            rasterize([], self.world, self.projection, MAX_PIXELS+1, 1, 1, 20)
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
