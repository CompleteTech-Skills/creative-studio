"""Numerical tests for the thin-lens depth-of-field preview."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_focus_depth import preview


class CameraFocusDepth(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.optics['depth_of_field']['enabled'] = True
        self.optics['depth_of_field']['focus_distance_m'] = 1.0

    def test_zero_at_focus_and_independent_blur_diameter(self):
        result = preview(self.optics, self.render, [0.5, 1.0, 2.0], 2.0)
        self.assertEqual(result['predicted_blur_px'][1]['blur_px'], 0)
        f, focus, stop = 0.05, 1.0, 2.8
        pixel_pitch = 0.036 / self.render['width']
        for depth, item in zip((0.5, 1.0, 2.0), result['predicted_blur_px']):
            expected = f * f * abs(depth - focus) / (stop * depth * (focus - f)) / pixel_pitch
            self.assertAlmostEqual(item['blur_px'], expected, places=12)
        self.assertIn('Thin lens', result['assumptions'])
        self.assertIn('not render evidence', result['assumptions'])

    def test_near_and_far_are_independent_thin_lens_boundaries(self):
        result = preview(self.optics, self.render, [], 2.0)
        f, focus, stop = 0.05, 1.0, 2.8
        circle = 2 * 0.036 / self.render['width']
        hyperfocal_term = f * f / (stop * circle)
        hyperfocal = hyperfocal_term + f
        near = hyperfocal_term * focus / (hyperfocal_term + focus - f)
        far = hyperfocal_term * focus / (hyperfocal_term - (focus - f))
        self.assertAlmostEqual(result['hyperfocal_m'], hyperfocal, places=12)
        self.assertAlmostEqual(result['near_m'], near, places=12)
        self.assertAlmostEqual(result['far_m'], far, places=12)
        for boundary in (result['near_m'], result['far_m']):
            blur = f * f * abs(boundary - focus) / (stop * boundary * (focus - f))
            self.assertAlmostEqual(blur / (0.036 / self.render['width']), 2.0, places=10)

    def test_hyperfocal_focus_has_unbounded_far_limit(self):
        f, stop = 0.05, 2.8
        circle = 2 * 0.036 / self.render['width']
        hyperfocal = f * f / (stop * circle) + f
        self.optics['depth_of_field']['focus_distance_m'] = hyperfocal
        result = preview(self.optics, self.render, [10000], 2.0)
        self.assertIsNone(result['far_m'])
        self.assertAlmostEqual(result['near_m'], hyperfocal / 2, places=12)

    def test_resolution_and_sensor_fit_change_pixel_mapping(self):
        base = preview(self.optics, self.render, [2.0], 2.0)
        doubled = deepcopy(self.render)
        doubled['width'] *= 2
        doubled['height'] *= 2
        doubled['max_pixels'] = doubled['width'] * doubled['height']
        high_res = preview(self.optics, doubled, [2.0], 2.0)
        self.assertAlmostEqual(high_res['predicted_blur_px'][0]['blur_px'],
                               2 * base['predicted_blur_px'][0]['blur_px'])
        self.assertGreater(high_res['near_m'], base['near_m'])
        self.assertLess(high_res['far_m'], base['far_m'])

        vertical = deepcopy(self.optics)
        vertical['projection']['sensor_fit'] = 'vertical'
        wide_render = deepcopy(self.render)
        wide_render['width'] = 720
        wide_render['max_pixels'] = 720 * wide_render['height']
        narrow_gate = preview(vertical, wide_render, [2.0], 2.0)
        horizontal = deepcopy(self.optics)
        horizontal['projection']['sensor_fit'] = 'horizontal'
        wide_horizontal = preview(horizontal, wide_render, [2.0], 2.0)
        self.assertAlmostEqual(narrow_gate['predicted_blur_px'][0]['blur_px'],
                               wide_horizontal['predicted_blur_px'][0]['blur_px'] / 2)

    def test_stopping_down_tightens_acceptable_distance_range(self):
        wide = preview(self.optics, self.render, [], 2.0)
        stopped = deepcopy(self.optics)
        stopped['depth_of_field']['f_stop'] = 8.0
        narrow = preview(stopped, self.render, [], 2.0)
        self.assertLess(narrow['near_m'], wide['near_m'])
        self.assertGreater(narrow['far_m'], wide['far_m'])

    def test_rejects_unsupported_disabled_and_invalid_inputs(self):
        anamorphic = deepcopy(self.optics)
        anamorphic['depth_of_field']['anamorphic_ratio'] = 1.5
        with self.assertRaisesRegex(ValueError, 'anamorphic'):
            preview(anamorphic, self.render, [], 2)
        disabled = deepcopy(self.optics)
        disabled['depth_of_field']['enabled'] = False
        with self.assertRaisesRegex(ValueError, 'enabled'):
            preview(disabled, self.render, [], 2)
        orthographic = deepcopy(self.optics)
        orthographic['projection'] = dict(type='orthographic', orthographic_height_m=3,
                                          shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        with self.assertRaisesRegex(ValueError, 'perspective'):
            preview(orthographic, self.render, [], 2)
        for focus in (0, 0.05, float('nan'), float('inf')):
            invalid = deepcopy(self.optics)
            invalid['depth_of_field']['focus_distance_m'] = focus
            with self.subTest(focus=focus), self.assertRaises(ValueError):
                preview(invalid, self.render, [], 2)
        for focal_length in (0, -1, float('nan'), float('inf')):
            invalid = deepcopy(self.optics)
            invalid['projection']['focal_length_mm'] = focal_length
            with self.subTest(focal_length=focal_length), self.assertRaises(ValueError):
                preview(invalid, self.render, [], 2)
        for blur in (0, -1, float('nan'), True):
            with self.subTest(blur=blur), self.assertRaises(ValueError):
                preview(self.optics, self.render, [], blur)
        for depth in (0, 0.05, float('nan'), True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                preview(self.optics, self.render, [depth], 2)


if __name__ == '__main__':
    unittest.main()
