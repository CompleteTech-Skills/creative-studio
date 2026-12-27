import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from rig_errors import RigError
from world_spline_carve import carve


class SplineCarveTests(unittest.TestCase):
    def test_reject_unrepresentable_sampling_steps(self):
        for depth in (1e-308, 5e-324):
            source = Heightfield(width=20, depth=depth, resolution=2,
                                 heights=[[0, 0], [1, 1]])
            with self.subTest(depth=depth), self.assertRaisesRegex(RigError, 'sampling budget'):
                carve(source, [[0, 0], [1, 0]], width=1e-309, falloff=1)

    def test_reject_unrepresentable_elevations(self):
        source = Heightfield()
        for elevation in (10**400, -(10**400)):
            with self.subTest(sign=elevation > 0), self.assertRaises(RigError):
                carve(source, [[0, 0], [1, 0]], width=1, falloff=1, elevation=elevation)

    def test_reject_controls_outside_terrain_before_sampling(self):
        source = Heightfield()
        for point in ([1e200, 0], [-1e200, 0], [0, 1e200], [0, -1e200]):
            with self.subTest(point=point), self.assertRaises(RigError):
                carve(source, [[0, 0], point], width=1, falloff=1)

    def test_reject_sampled_spline_overshoot(self):
        source = Heightfield()
        # All controls fit, but the curve bows beyond the ribbon's allowed edge.
        with self.assertRaisesRegex(RigError, 'Path exceeds terrain bounds'):
            carve(source, [[-5, 9.4], [0, 9.4], [5, 0]], width=1, falloff=1)

    def assert_ribbon(self, terrain, ribbon):
        ribbon.validate()
        vertices = np.asarray(ribbon.vertices)
        self.assertEqual(len(ribbon.texcoords), len(vertices))
        for x, y, z in vertices:
            self.assertAlmostEqual(y, terrain.sample(float(x), float(z))['height'], delta=.001)
        for face in ribbon.triangles:
            a, b, c = vertices[face]
            self.assertGreater(np.cross(b-a, c-a)[1], 0)

    def test_bed_edge_includes_mesh_center_on_both_axes(self):
        for size, n, start, end, offset in ((30, 23, -5, 5, .5), (20, 11, -1.6, .4, .1)):
            source = Heightfield(width=size, depth=size, resolution=n, heights=np.ones((n, n)))
            for points in ([[start, offset], [end, offset]], [[offset, start], [offset, end]]):
                with self.subTest(points=points):
                    result, _ = carve(source, points, width=2*offset, falloff=1, elevation=0)
                    self.assertEqual(result.heights[n//2, n//2], 0)

    def test_diagonal_bed_edge_and_near_miss(self):
        source = Heightfield(width=20, depth=20, resolution=3, heights=np.ones((3, 3)))
        # The origin projects to (-.75, 1), exactly 1.25 m from the only candidate.
        points = [[-5, -2.1875], [1, 2.3125]]
        for falloff in (1, 1e-15):
            with self.subTest(falloff=falloff):
                result, _ = carve(source, points, width=2.5, falloff=falloff)
                self.assertEqual(result.heights[1, 1], 0)

        for width in (2.5 - 1e-10, math.nextafter(2.5, 0)):
            with self.subTest(width=width), self.assertRaisesRegex(RigError, 'bed misses'):
                carve(source, points, width=width, falloff=1)

    def test_long_span_does_not_widen_narrow_bed(self):
        source = Heightfield(width=10000, depth=10000, resolution=3,
                             heights=np.full((3, 3), 2.0))
        # The closest sample is 5e-12 m from the origin, beyond even the bank.
        for points in ([[-4500, 5e-12], [4500, 5e-12]],
                       [[5e-12, -4500], [5e-12, 4500]]):
            with self.subTest(points=points), self.assertRaisesRegex(RigError, 'bed misses'):
                carve(source, points, width=2e-12, falloff=1e-12)

    def test_reject_underflowed_half_width(self):
        source = Heightfield(width=10000, depth=10000, resolution=5)
        with self.assertRaisesRegex(RigError, 'half-width'):
            carve(source, [[-4000, 0], [4000, 5e-324]], width=5e-324, falloff=1)

    def test_long_span_preserves_narrow_bank(self):
        source = Heightfield(width=10000, depth=10000, resolution=5,
                             heights=np.full((5, 5), 2.0))
        # Along the middle row, x = -2500 is in the bed, 0 halfway up the
        # bank, and 2500 beyond it. The origin projects between samples.
        result, _ = carve(source, [[-4000, 0], [4000, 3e-12]], width=2e-12, falloff=1e-12)
        np.testing.assert_allclose(result.heights[2, 1:4], [0, 1, 2], atol=1e-14)

    def test_reject_bed_between_grid_rows(self):
        source = Heightfield(width=20, depth=20, resolution=3, heights=np.full((3, 3), 2.0))
        # The bank misses the grid, just touches it, or reaches it without the bed.
        for falloff in (1, 1.5, 2):
            with self.subTest(falloff=falloff), self.assertRaisesRegex(RigError, 'resolution'):
                carve(source, [[-5, 2], [5, 2]], width=1, falloff=falloff, elevation=0)
        np.testing.assert_array_equal(source.heights, 2.0)

        # The same narrow bed can be represented on a grid row.
        result, _ = carve(source, [[-5, 0], [5, 0]], width=1, falloff=1, elevation=0)
        self.assertEqual(result.sample(0, 0)['height'], 0)

    def test_straight_rectangular_road_and_falloff(self):
        source = Heightfield(width=20, depth=10, resolution=81, elevation=3,
                             heights=np.full((81, 81), 2.0))
        result, ribbon = carve(source, [[-6, 0], [6, 0]], width=2, falloff=2, elevation=0)
        self.assert_ribbon(result, ribbon)
        self.assertEqual(source.sample(0, 0)['height'], 2)
        self.assertAlmostEqual(result.sample(0, 0)['height'], 0)
        self.assertAlmostEqual(result.sample(0, 2)['height'], 1)
        self.assertEqual(result.sample(0, 4)['height'], 2)
        # Smoothstep has vanishing derivative at both bank boundaries.
        for z in (1.125, 2.875):
            self.assertLess(abs(result.sample(0, z)['height'] - (0 if z < 2 else 2)), .03)

    def test_flat_bed_at_elevation_limits_preserves_lod(self):
        for height in (-10, 10):
            with self.subTest(height=height):
                heights = np.full((21, 21), float(height))
                source = Heightfield(width=20, depth=20, resolution=21,
                                     elevation=10, heights=heights)
                result, _ = carve(source, [[-4, 0], [4, 0]], width=2, falloff=5,
                                  elevation=height)
                np.testing.assert_array_equal(result.heights, heights)
                result.lod_mesh(2).validate()

    def test_curved_hillside_and_distant_ground(self):
        n = 65
        x, z = np.meshgrid(np.linspace(-10, 10, n), np.linspace(-6, 6, n))
        heights = .2*x + .1*z
        source = Heightfield(width=20, depth=12, resolution=n, elevation=5, heights=heights)
        result, ribbon = carve(source, [[-7, -2], [-3, -1], [2, 1], [6, 2]],
                               width=1.5, falloff=1.5, elevation=.3)
        self.assert_ribbon(result, ribbon)
        self.assertEqual(result.sample(0, -5)['height'], source.sample(0, -5)['height'])
        self.assertTrue(np.array_equal(source.heights, heights))
        self.assertTrue(np.any(result.heights != heights))

    def test_reject_invalid_paths_and_limits(self):
        source = Heightfield(width=10, depth=10, resolution=33, elevation=2,
                             heights=np.zeros((33, 33)), max_slope=5)
        original = source.heights.copy()
        for points, kwargs in [([[0, 0], [0, 0]], {}),
                               ([[-4.8, 0], [4.8, 0]], {'width': 2}),
                               ([[-2, 0], [2, 0]], {'elevation': 3}),
                               ([[-2, 0], [2, 0]], {'elevation': 2})]:
            with self.subTest(points=points, kwargs=kwargs), self.assertRaises(RigError):
                carve(source, points, width=kwargs.pop('width', 1), falloff=1, **kwargs)
        np.testing.assert_array_equal(source.heights, original)


if __name__ == '__main__':
    unittest.main()
