"""Hand-calculated, offline numerical oracles for Camera3D projection."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_math import projection_matrix, project, unproject, world_transform
import test_rig_gate
import verify_public_delivery


class ProjectionGateSelection(unittest.TestCase):
    def test_projection_oracles_run_in_schema_math_not_2d(self):
        name = Path(__file__).name
        self.assertEqual(name, 'test_rig_camera3d_projection_oracles.py')
        self.assertIn(name, test_rig_gate.GROUPS['schema-math'])
        self.assertNotIn(name, verify_public_delivery.regression_modules('2d'))
        compatibility = (p.name for p in (ROOT / 'tests').glob('test_*.py')
                         if not p.name.startswith(('test_rig_', 'test_model3d_',
                                                   'test_render3d_', 'test_animation3d_')))
        self.assertNotIn(name, compatibility)


class CameraProjectionOracles(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        # 8 by 4 pixels, square pixels, 50 mm lens, 36 by 24 mm sensor.
        self.render.update(width=8, height=4, max_pixels=32)
        self.optics['projection'].update(near_clip_m=1, far_clip_m=10)
        self.source_optics = deepcopy(self.optics)
        self.source_render = deepcopy(self.render)
        self.world = world_transform({
            'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]
        })

    def assert_point_close(self, actual, expected):
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(float(got), want, places=10)

    def test_center_and_off_axis_perspective_points_at_two_depths(self):
        matrix = projection_matrix(self.optics, self.render)
        # The fitted 36 mm gate and 50 mm lens give 1.44 m of
        # horizontal view at z=-2. x=.36 m therefore lands 2 px right
        # of center. Doubling both x and depth keeps that pixel unchanged.
        cases = (
            ([0, 0, -2], [4, 2], 1 / 9),
            ([.36, 0, -2], [6, 2], 1 / 9),
            ([0, 0, -4], [4, 2], 2 / 3),
            ([.72, 0, -4], [6, 2], 2 / 3),
        )
        for point, pixel, ndc_depth in cases:
            with self.subTest(point=point):
                result = project(point, self.world, matrix, 8, 4)
                self.assert_point_close(result['pixel'], pixel)
                self.assertAlmostEqual(result['ndc'][2], ndc_depth, places=10)
                self.assert_point_close(
                    unproject(pixel, ndc_depth, self.world, matrix, 8, 4), point
                )
        self.assertEqual(self.optics, self.source_optics)
        self.assertEqual(self.render, {
            **self.source_render, 'width': 8, 'height': 4, 'max_pixels': 32
        })

    def test_orthographic_lateral_pixel_position_is_depth_independent(self):
        self.optics['projection'] = dict(
            type='orthographic', orthographic_height_m=4,
            near_clip_m=.1, far_clip_m=10, shift_x=0, shift_y=0,
        )
        matrix = projection_matrix(self.optics, self.render)
        near = project([1, 0, -1], self.world, matrix, 8, 4)
        far = project([1, 0, -8], self.world, matrix, 8, 4)
        self.assert_point_close(near['pixel'], [5, 2])
        self.assert_point_close(far['pixel'], [5, 2])

    def test_shifted_lens_uses_independently_calculated_principal_point(self):
        # shift_x=.25 moves the principal point right by .25*8 = 2 px;
        # shift_y=-.25 moves it down by .25*4 = 1 px in top-left raster coords.
        self.optics['projection']['shift_x'] = .25
        self.optics['projection']['shift_y'] = -.25
        matrix = projection_matrix(self.optics, self.render)
        center = project([0, 0, -2], self.world, matrix, 8, 4)
        self.assert_point_close(center['pixel'], [6, 3])
        self.assert_point_close(
            unproject([6, 3], center['ndc'][2], self.world, matrix, 8, 4),
            [0, 0, -2],
        )


if __name__ == '__main__':
    unittest.main()
