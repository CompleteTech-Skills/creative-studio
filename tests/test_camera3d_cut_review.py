"""Numerical review of adjacent evaluated Camera3D cuts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_cut_review import review_adjacent_cuts
from camera3d_math import look_at, projection_matrix, world_transform


class Camera3DCutReviewTests(unittest.TestCase):
    def setUp(self):
        self.optics = {'schema_version': 1, 'kind': 'camera3d-optics', 'id': 'optics', 'version': '1.0.0',
                       'projection': {'type': 'perspective', 'focal_length_mm': 50,
                           'sensor_width_mm': 36, 'sensor_height_mm': 24, 'sensor_fit': 'horizontal',
                           'shift_x': 0, 'shift_y': 0, 'near_clip_m': .1, 'far_clip_m': 100},
                       'depth_of_field': {'enabled': False, 'focus_distance_m': 5, 'f_stop': 2.8,
                           'aperture_blades': 0, 'aperture_rotation_rad': 0, 'anamorphic_ratio': 1}}
        self.render = {'schema_version': 1, 'kind': 'camera3d-render', 'id': 'render', 'version': '1.0.0',
                       'width': 360, 'height': 240, 'pixel_aspect': {'numerator': 1, 'denominator': 1},
                       'overscan': 1, 'gate_fit': 'crop', 'output': 'png', 'color_space': 'srgb',
                       'transparent': False, 'max_pixels': 86400}
        self.axis = {'origin': [0, 0, 0], 'direction': [0, 0, -1]}

    def sample(self, shot_id, x=1, optics=None):
        optics = deepcopy(self.optics if optics is None else optics)
        render = deepcopy(self.render)
        world = world_transform({'translation': [x, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]})
        return {'shot_id': shot_id, 'world_matrix': world,
                'projection_matrix': projection_matrix(optics, render), 'render': render}

    def review(self, outgoing, incoming, landmarks, **kwargs):
        return review_adjacent_cuts([{'outgoing': outgoing, 'incoming': incoming}], landmarks,
                                    self.axis, **kwargs)['cuts'][0]

    def test_consistent_two_camera_exchange_retains_source_shot_ids(self):
        a = self.sample('shot-a', x=0)
        b_world = world_transform({'translation': [1, 0, 0],
                                   'rotation': look_at([1, 0, 0], [0, 0, -5]).tolist(),
                                   'scale': [1, 1, 1]})
        b = self.sample('shot-b', x=1)
        b['world_matrix'] = b_world
        result = self.review(a, b, {'hero': [0, 0, -5]})
        self.assertEqual((result['outgoing_shot_id'], result['incoming_shot_id']), ('shot-a', 'shot-b'))
        hero = result['landmarks']['hero']
        self.assertEqual(hero['status'], 'measured')
        self.assertNotEqual(a['world_matrix'].tolist(), b['world_matrix'].tolist())
        self.assertLess(hero['position_change_px'], 1e-7)
        self.assertLess(hero['scale_ratio'], 1.1)

    def test_reversed_axis_crossing_is_reported_in_cut_order(self):
        result = self.review(self.sample('left-shot', x=-1), self.sample('right-shot', x=1), {'hero': [0, 0, -5]})
        finding = next(item for item in result['findings'] if item['type'] == 'action_axis_crossing')
        self.assertEqual((finding['from_shot_id'], finding['to_shot_id']), ('left-shot', 'right-shot'))
        reverse = self.review(self.sample('right-shot', x=1), self.sample('left-shot', x=-1), {'hero': [0, 0, -5]})
        finding = next(item for item in reverse['findings'] if item['type'] == 'action_axis_crossing')
        self.assertEqual((finding['from_shot_id'], finding['to_shot_id']), ('right-shot', 'left-shot'))

    def test_axis_crossing_is_reported_when_landmark_is_unprojectable(self):
        result = self.review(self.sample('left-shot', x=-1), self.sample('right-shot', x=1),
                             {'hero': [0, 0, 5]})
        self.assertEqual(result['landmarks']['hero']['status'], 'indeterminate')
        finding = next(item for item in result['findings'] if item['type'] == 'action_axis_crossing')
        self.assertEqual((finding['from_shot_id'], finding['to_shot_id']), ('left-shot', 'right-shot'))

    def test_lens_change_reports_scale_change(self):
        long = deepcopy(self.optics)
        long['projection']['focal_length_mm'] = 100
        result = self.review(self.sample('wide'), self.sample('long', optics=long), {'hero': [0, 0, -5]})
        self.assertNotAlmostEqual(result['landmarks']['hero']['scale_ratio'], 1)
        self.assertIn('scale_change', [item['type'] for item in result['findings']])

    def test_shifted_optics_changes_measured_screen_position(self):
        shifted = deepcopy(self.optics)
        shifted['projection']['shift_x'] = .2
        result = self.review(self.sample('neutral'), self.sample('shifted', optics=shifted), {'hero': [0, 0, -5]})
        self.assertGreater(abs(result['landmarks']['hero']['position_delta_px'][0]), 1)
        self.assertIn('position_change', [item['type'] for item in result['findings']])

    def test_caller_threshold_changes_findings_but_keeps_measurements(self):
        shifted = deepcopy(self.optics)
        shifted['projection']['shift_x'] = .2
        a, b = self.sample('neutral'), self.sample('shifted', optics=shifted)
        default = self.review(a, b, {'hero': [0, 0, -5]})
        relaxed = self.review(a, b, {'hero': [0, 0, -5]}, thresholds={'position_px': 100})
        self.assertIn('position_change', [item['type'] for item in default['findings']])
        self.assertNotIn('position_change', [item['type'] for item in relaxed['findings']])
        self.assertEqual(relaxed['landmarks']['hero']['status'], 'measured')
        self.assertGreater(relaxed['landmarks']['hero']['position_change_px'], 0)

    def test_subject_behind_camera_is_indeterminate(self):
        result = self.review(self.sample('front'), self.sample('back'), {'hero': [0, 0, 5]})
        self.assertEqual(result['landmarks']['hero']['status'], 'indeterminate')

    def test_camera_on_axis_is_indeterminate(self):
        result = self.review(self.sample('on-axis', x=0), self.sample('off-axis', x=1), {'hero': [0, 0, -5]})
        self.assertEqual(result['landmarks']['hero']['action_axis']['status'], 'indeterminate')

    def test_intentional_cut_retains_measurements_and_suppresses_findings(self):
        shifted = deepcopy(self.optics)
        shifted['projection']['shift_x'] = .2
        result = self.review(self.sample('a'), self.sample('b', optics=shifted), {'hero': [0, 0, -5]},
                             intentional_cuts=[0])
        self.assertTrue(result['intentional'])
        self.assertEqual(result['landmarks']['hero']['status'], 'measured')
        self.assertEqual(result['findings'], [])


if __name__ == '__main__':
    unittest.main()
