"""Read-only staging checks for evaluated Camera3D samples."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import camera3d_staging_qa as staging
import camera3d_math


def evaluated(frame, camera):
    return {'time': frame, 'world_matrix': [[1, 0, 0, camera[0]],
            [0, 1, 0, camera[1]], [0, 0, 1, camera[2]], [0, 0, 0, 1]]}


def box(minimum, maximum):
    return {'minimum': minimum, 'maximum': maximum}


class Camera3DStagingQATests(unittest.TestCase):
    def shot(self, frame, camera, subject_id='lead', subject=(0, 0, -10),
             obstacles=None, actors=None, dialogue_pair=None):
        return staging.scene_shot(evaluated(frame, camera), subject_id=subject_id,
                                  subject_world=subject, obstacles=obstacles or {},
                                  actors=actors, dialogue_pair=dialogue_pair)

    def test_scene_shot_preserves_exact_frame_and_world_positions(self):
        frame = {'frame': 12, 'subframe_ticks': 250000}
        shot = self.shot(frame, [0, 1, 2], subject=[0, 1, -5])
        self.assertEqual(shot['time'], frame)
        self.assertEqual(shot['camera_world'], [0, 1, 2])
        self.assertEqual(shot['subjects']['lead'], [0, 1, -5])

    def test_scene_shot_reads_subject_world_position_from_evaluated_node(self):
        value = evaluated({'frame': 13, 'subframe_ticks': 0}, [0, 1, 2])
        value['nodes'] = {'lead': {'world_matrix': [[1, 0, 0, 3],
                              [0, 1, 0, 4], [0, 0, 1, -5], [0, 0, 0, 1]]}}
        shot = staging.scene_shot(value, subject_id='lead', obstacles={})
        self.assertEqual(shot['subjects']['lead'], [3, 4, -5])

    def test_wall_occludes_and_reports_frame_object_and_clear_nudge(self):
        frames = [self.shot({'frame': 17, 'subframe_ticks': 0}, [0, 0, 0], obstacles={
            'wall-west': box([-1, -1, -6], [0.1, 1, -4])})]
        finding, = [item for item in staging.check_staging(frames) if item['code'] == 'CAM_OCCLUDED']
        self.assertEqual(finding['frame'], frames[0]['time'])
        self.assertEqual(finding['objects'], ['wall-west'])
        self.assertIn('nudge_m', finding)
        self.assertTrue(any(abs(float(value)) > 0 for value in finding['nudge_m']))

    def test_near_miss_respects_configurable_sight_radius(self):
        frames = [self.shot({'frame': 3, 'subframe_ticks': 0}, [0, 0, 0], obstacles={
            'post': box([0.2, -0.2, -6], [0.4, 0.2, -4])})]
        self.assertFalse(any(item['code'] == 'CAM_OCCLUDED' for item in
                             staging.check_staging(frames, sight_radius_m=0.1)))
        self.assertTrue(any(item['code'] == 'CAM_OCCLUDED' for item in
                            staging.check_staging(frames, sight_radius_m=0.25)))

    def test_obstacles_beyond_finite_camera_subject_segment_do_not_block(self):
        frames = [self.shot({'frame': 8, 'subframe_ticks': 0}, [0, 0, 0], obstacles={
            'behind-camera': box([-1, -1, 1], [1, 1, 2]),
            'past-subject': box([-1, -1, -12], [1, 1, -11])})]
        self.assertFalse(any(item['code'] == 'CAM_OCCLUDED' for item in staging.check_staging(frames)))

    def test_reverse_angle_cut_reports_exact_later_frame_and_nudge(self):
        pair = ('a', 'b')
        actors = {'a': [-1, 0, 0], 'b': [1, 0, 0]}
        frames = [self.shot({'frame': 20, 'subframe_ticks': 0}, [0, 0, 2], actors=actors, dialogue_pair=pair),
                  self.shot({'frame': 21, 'subframe_ticks': 500000}, [0, 0, -2], actors=actors, dialogue_pair=pair)]
        finding, = [item for item in staging.check_staging(frames) if item['code'] == 'CAM_AXIS_CROSS']
        self.assertEqual(finding['frame'], frames[1]['time'])
        self.assertEqual(finding['objects'], ['a', 'b'])
        self.assertIn('nudge_m', finding)

    def test_same_side_dialogue_cuts_pass(self):
        actors = {'a': [-1, 0, 0], 'b': [1, 0, 0]}
        frames = [self.shot({'frame': 1, 'subframe_ticks': 0}, [0, 0, 2], actors=actors, dialogue_pair=('a', 'b')),
                  self.shot({'frame': 2, 'subframe_ticks': 0}, [0.2, 0, 3], actors=actors, dialogue_pair=('a', 'b'))]
        self.assertFalse(any(item['code'] == 'CAM_AXIS_CROSS' for item in staging.check_staging(frames)))

    def test_on_axis_and_coincident_actors_are_explicit_degenerate_cases(self):
        actors = {'a': [-1, 0, 0], 'b': [1, 0, 0]}
        on_axis = [self.shot({'frame': 1, 'subframe_ticks': 0}, [0, 0, 2], actors=actors, dialogue_pair=('a', 'b')),
                   self.shot({'frame': 2, 'subframe_ticks': 0}, [0, 0, 0], actors=actors, dialogue_pair=('a', 'b')),
                   self.shot({'frame': 3, 'subframe_ticks': 0}, [0, 0, -2], actors=actors, dialogue_pair=('a', 'b'))]
        coincident_actors = {'a': [0, 0, 0], 'b': [0, 0, 0]}
        coincident = [self.shot({'frame': 4, 'subframe_ticks': 0}, [0, 0, 1], actors=coincident_actors, dialogue_pair=('a', 'b')),
                      self.shot({'frame': 5, 'subframe_ticks': 0}, [0, 0, -1], actors=coincident_actors, dialogue_pair=('a', 'b'))]
        for frames, reason in ((on_axis, 'on-axis'), (coincident, 'coincident-actors')):
            with self.subTest(frames=frames):
                result = staging.check_staging(frames)
                self.assertFalse(any(item['code'] == 'CAM_AXIS_CROSS' for item in result))
                undefined = [item for item in result if item['code'] == 'CAM_AXIS_UNDEFINED']
                self.assertTrue(undefined)
                self.assertTrue(any(item['reason'] == reason for item in undefined))

    def test_input_is_unchanged(self):
        raw = evaluated({'frame': 6, 'subframe_ticks': 0}, [0, 0, 0])
        obstacle_map = {'wall': box([-1, -1, -6], [1, 1, -4])}
        before = deepcopy((raw, obstacle_map))
        shot = staging.scene_shot(raw, subject_id='lead', subject_world=[0, 0, -10],
                                  obstacles=obstacle_map)
        staging.check_staging([shot])
        self.assertEqual((raw, obstacle_map), before)

    def test_rejects_negative_radius_and_invalid_obstacle_id(self):
        with self.assertRaises(ValueError):
            staging.check_staging([], sight_radius_m=-0.01)
        with self.assertRaises(ValueError):
            self.shot({'frame': 1, 'subframe_ticks': 0}, [0, 0, 0], obstacles={'': box([0, 0, 0], [1, 1, 1])})

    def test_subject_radius_fan_finds_torso_edge_occlusion_with_clear_center(self):
        # The center ray at x=0 misses this narrow obstruction; a torso edge
        # ray for a 0.66 m wide subject passes through it.
        frames = [self.shot({'frame': 30, 'subframe_ticks': 0}, [0, 0, 0],
                            subject=[0, 0, -5], obstacles={
                                'edge-post': box([0.12, -0.04, -2.6], [0.16, 0.04, -2.4])})]
        self.assertFalse(staging.check_staging(frames, subject_radius_m=0.0))
        findings = staging.check_staging(frames, subject_radius_m=0.33)
        occluded, = [item for item in findings if item['code'] == 'CAM_OCCLUDED']
        self.assertEqual(occluded['objects'], ['edge-post'])

    def test_unsuccessful_post_nudge_reports_residual_grazing(self):
        # A broad slab catches every bounded candidate sightline, so no
        # suggested offset can be represented as clear.
        frames = [self.shot({'frame': 31, 'subframe_ticks': 0}, [0, 0, 0],
                            subject=[0, 0, -5], obstacles={
                                'curtain': box([-20, -20, -3], [20, 20, -2])})]
        findings = staging.check_staging(frames, subject_radius_m=0.33,
                                         sight_radius_m=0.01, nudge_m=0.01)
        occluded, = [item for item in findings if item['code'] == 'CAM_OCCLUDED']
        self.assertNotIn('nudge_m', occluded)
        self.assertTrue(occluded.get('residual_grazing'))

    def test_small_nudge_is_rechecked_against_full_subject_fan(self):
        frames = [self.shot({'frame': 34, 'subframe_ticks': 0}, [0, 0, 0],
                            subject=[0, 0, -5], obstacles={
                                'edge-post': box([0.12, -0.04, -2.6], [0.16, 0.04, -2.4])})]
        findings = staging.check_staging(frames, subject_radius_m=0.33, nudge_m=0.1)
        occluded, = [item for item in findings if item['code'] == 'CAM_OCCLUDED']
        self.assertIn('nudge_m', occluded)
        self.assertLessEqual(sum(value * value for value in occluded['nudge_m']) ** 0.5, 0.1)
        self.assertFalse(occluded.get('residual_grazing', False))

    def test_translated_camera_uses_projection_and_warns_when_subject_exits_frustum(self):
        # At 5.5 m, a 2.3 m lateral translation is about 22.7 degrees,
        # outside a 50 mm lens on a 36 mm sensor (about 19.8 degree half-FOV).
        evaluated_camera = evaluated({'frame': 32, 'subframe_ticks': 0}, [0, 0, 0])
        optics = {'schema_version': 1, 'kind': 'camera3d-optics', 'id': 'test-optics',
                  'version': '1.0.0', 'projection': {
                      'type': 'perspective', 'focal_length_mm': 50,
                      'sensor_width_mm': 36, 'sensor_height_mm': 24,
                      'sensor_fit': 'horizontal', 'shift_x': 0, 'shift_y': 0,
                      'near_clip_m': 0.1, 'far_clip_m': 100},
                  'depth_of_field': {'enabled': False, 'focus_distance_m': 5,
                      'f_stop': 2.8, 'aperture_blades': 7,
                      'aperture_rotation_rad': 0, 'anamorphic_ratio': 1}}
        render = {'schema_version': 1, 'kind': 'camera3d-render', 'id': 'test-render',
                  'version': '1.0.0', 'width': 360, 'height': 240,
                  'pixel_aspect': {'numerator': 1, 'denominator': 1},
                  'overscan': 1, 'gate_fit': 'crop', 'output': 'png',
                  'color_space': 'srgb', 'transparent': False, 'max_pixels': 86400}
        projection = camera3d_math.projection_matrix(optics, render).tolist()
        shot = staging.scene_shot(
            evaluated_camera, subject_id='lead', subject_world=[0, 0, -5.5],
            obstacles={'wall': box([-1, -1, -3], [2.2, 1, -2])},
            camera_projection={'projection_matrix': projection})
        findings = staging.check_staging([shot], nudge_m=2.3)
        offscreen, = [item for item in findings if item['code'] == 'CAM_SUBJECT_OFFSCREEN']
        self.assertEqual(offscreen['frame'], shot['time'])
        occluded, = [item for item in findings if item['code'] == 'CAM_OCCLUDED']
        self.assertGreater(sum(value * value for value in occluded['nudge_m']) ** 0.5, 0)
        translated = deepcopy(shot['camera_world_matrix'])
        translated[0][3] += 2.3
        self.assertFalse(camera3d_math.frustum_contains(
            shot['subjects']['lead'], translated, projection))
        self.assertEqual(len(occluded['suggested_rotation']), 4)

    def test_subject_radius_must_be_finite_and_nonnegative(self):
        for radius in (-0.01, float('inf'), float('nan'), True, '0.3'):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                staging.check_staging([], subject_radius_m=radius)

    def test_legacy_scene_shot_and_checker_calls_keep_center_sightline_contract(self):
        shot = self.shot({'frame': 33, 'subframe_ticks': 0}, [0, 0, 0], subject=[0, 0, -5],
                         obstacles={'edge-post': box([0.25, -0.04, -2.6], [0.29, 0.04, -2.4])})
        self.assertNotIn('subject_radius_m', shot)
        self.assertEqual(staging.check_staging([shot]), [])


if __name__ == '__main__':
    unittest.main()
