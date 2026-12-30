import array
import copy
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_occlusion import apply_ao_preview
from rig_errors import RigError


def camera(projection_width=4.0, *, z=0.0):
    world = np.eye(4, dtype=np.float64)
    world[2, 3] = z
    near, far = .1, 100.0
    projection = np.array([[2 / projection_width, 0, 0, 0],
                           [0, 2 / projection_width, 0, 0],
                           [0, 0, -2 / (far - near), -(far + near) / (far - near)],
                           [0, 0, 0, 1]], dtype=np.float64)
    return world, projection


def passes(depth, normals=None, visibility=None):
    height, width = len(depth), len(depth[0])
    normals = normals or [[(0, 0, 1) for _ in range(width)] for _ in range(height)]
    visibility = visibility or [[1 for _ in range(width)] for _ in range(height)]
    layout = {'depth': ('depth', ('z',)), 'normal': ('normal', ('nx', 'ny', 'nz')),
              'visibility': ('matte', ('coverage',))}
    values = {
        'depth': {'z': array.array('f', [v for row in depth for v in row])},
        'normal': {name: array.array('f', [pixel[i] for row in normals for pixel in row])
                   for i, name in enumerate(('nx', 'ny', 'nz'))},
        'visibility': {'coverage': array.array('f', [v for row in visibility for v in row])},
    }
    buffers = {name: {'kind': kind, 'width': width, 'height': height,
                      'camera': 'camera', 'frame': 4, 'view_layer': 'main',
                      'channels': values[name]}
               for name, (kind, _) in layout.items()}
    return layout, buffers


class OcclusionPreviewTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('ambient-occlusion', 'ao-preview')
        self.effect['policy']['allow_approximation'] = True

    def run_ao(self, depth, *, radius=1.5, strength=1.0, normals=None,
               visibility=None, projection_width=4.0, camera_z=0.0,
               lighting_occluded=False):
        self.effect['operation']['parameters'].update(distance_m=radius, strength=strength)
        layout, buffers = passes(depth, normals, visibility)
        world, projection = camera(projection_width, z=camera_z)
        return apply_ao_preview(self.effect, layout, buffers, world, projection,
                                lighting_occluded=lighting_occluded)

    def test_flat_plane_stays_open_and_returns_separate_factor(self):
        result = self.run_ao([[2.0] * 5 for _ in range(5)])
        np.testing.assert_array_equal(result, np.ones((5, 5)))
        self.assertEqual(result.dtype, np.float64)

    def test_recessed_corner_is_darkened_and_strength_scales_factor(self):
        depth = [[1.0] * 5 for _ in range(5)]
        depth[2][2] = 2.0
        full = self.run_ao(depth, radius=1.5, strength=1)
        half = self.run_ao(depth, radius=1.5, strength=.5)
        self.assertLess(full[2, 2], 1.0)
        self.assertAlmostEqual(1.0 - half[2, 2], (1.0 - full[2, 2]) / 2)

    def test_nearby_geometry_outside_radius_does_not_occlude(self):
        depth = [[2.0] * 5 for _ in range(5)]
        depth[2][4] = .5
        result = self.run_ao(depth, radius=1.5, projection_width=20.0)
        self.assertEqual(result[2, 2], 1.0)

    def test_background_holes_are_preserved_as_open(self):
        depth = [[2.0] * 5 for _ in range(5)]
        depth[2][2] = 0.0
        visibility = [[1] * 5 for _ in range(5)]
        visibility[2][2] = 0.0
        result = self.run_ao(depth, visibility=visibility)
        self.assertEqual(result[2, 2], 1.0)

    def test_reconstruction_is_relative_to_camera_distance(self):
        depth = [[1.0] * 5 for _ in range(5)]
        depth[2][2] = 2.0
        near = self.run_ao(depth, camera_z=0.0)
        moved = self.run_ao(depth, camera_z=30.0)
        np.testing.assert_allclose(moved, near)

    def test_mismatched_pass_metadata_is_rejected(self):
        layout, buffers = passes([[2.0] * 3 for _ in range(3)])
        buffers['normal']['camera'] = 'other-camera'
        world, projection = camera()
        with self.assertRaises(ValueError):
            apply_ao_preview(self.effect, layout, buffers, world, projection)

    def test_approximation_requires_explicit_consent(self):
        self.effect['policy']['allow_approximation'] = False
        layout, buffers = passes([[2.0] * 3 for _ in range(3)])
        world, projection = camera()
        with self.assertRaises(RigError):
            apply_ao_preview(self.effect, layout, buffers, world, projection)

    def test_already_occluded_lighting_is_rejected(self):
        layout, buffers = passes([[2.0] * 3 for _ in range(3)])
        world, projection = camera()
        with self.assertRaises(RigError):
            apply_ao_preview(self.effect, layout, buffers, world, projection,
                             lighting_occluded=True)

    def test_inputs_are_not_modified_and_work_is_bounded(self):
        depth = [[2.0] * 5 for _ in range(5)]
        depth[2][2] = 3.0
        layout, buffers = passes(depth)
        before = copy.deepcopy(buffers)
        world, projection = camera()
        result = apply_ao_preview(self.effect, layout, buffers, world, projection)
        self.assertEqual(buffers, before)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(((result >= 0) & (result <= 1)).all())


if __name__ == '__main__':
    unittest.main()
