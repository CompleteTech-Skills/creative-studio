"""Screen direction tests using the canonical camera projection math."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import camera3d_math
from continuity_screen_direction import analyze_cut


OPTICS = {
    'schema_version': 1,
    'kind': 'camera3d-optics',
    'id': 'test',
    'version': '1.0.0',
    'projection': {
        'type': 'perspective', 'focal_length_mm': 50,
        'sensor_width_mm': 36, 'sensor_height_mm': 24,
        'sensor_fit': 'horizontal', 'shift_x': 0, 'shift_y': 0,
        'near_clip_m': .1, 'far_clip_m': 100,
    },
    'depth_of_field': {
        'enabled': False, 'focus_distance_m': 5, 'f_stop': 2.8,
        'aperture_blades': 7, 'aperture_rotation_rad': 0,
        'anamorphic_ratio': 1,
    },
}
RENDER = {
    'schema_version': 1, 'kind': 'camera3d-render', 'id': 'test',
    'version': '1.0.0', 'width': 100, 'height': 100,
    'pixel_aspect': {'numerator': 1, 'denominator': 1},
    'overscan': 1, 'gate_fit': 'crop', 'output': 'png',
    'color_space': 'srgb', 'transparent': False, 'max_pixels': 10000,
}
PROJECTION = camera3d_math.projection_matrix(OPTICS, RENDER).tolist()


def camera(reverse=False, x=0):
    matrix = np.eye(4)
    if reverse:
        matrix[0, 0] = matrix[2, 2] = -1
        matrix[2, 3] = -10
    matrix[0, 3] = x
    return matrix.tolist()


def time(numerator, denominator=24):
    return {'numerator': numerator, 'denominator': denominator}


def fps(numerator):
    return {'numerator': numerator, 'denominator': 1}


def sample(at, rate, frame, x, *, camera_world=None, z=-5):
    return {
        'time': at,
        'fps': rate,
        'frame': frame,
        'world_anchor': [x, 0, z],
        'camera_world_matrix': camera_world or camera(),
        'projection_matrix': PROJECTION,
        'render_size': [100, 100],
        'frame_hash': f'{frame:064x}',
        'camera_hash': f'{frame + 100:064x}',
    }


def side(samples):
    return {'subject_id': 'hero', 'samples': samples}


def analyze(outgoing, incoming, **kwargs):
    return analyze_cut(side(outgoing), side(incoming), **kwargs)


class ScreenDirectionTests(unittest.TestCase):
    def test_continuous_travel_with_moving_camera_and_unequal_rates(self):
        outgoing = [
            sample(time(0, 1), fps(24), 0, -1),
            sample(time(1), fps(24), 1, 0),
        ]
        incoming = [
            sample(time(1, 12), fps(12), 2, .5, camera_world=camera(x=.25)),
            sample(time(1, 6), fps(12), 3, 1.5, camera_world=camera(x=.5)),
        ]

        result = analyze(outgoing, incoming, tolerance_px=.5)

        self.assertEqual(result['status'], 'continuous')
        evidence = result['evidence']
        self.assertGreater(evidence['outgoing']['signed_screen_displacement_px'], 0)
        self.assertGreater(evidence['incoming']['signed_screen_displacement_px'], 0)
        self.assertEqual(evidence['tolerance_px'], .5)
        self.assertEqual(
            [item['frame_hash'] for item in evidence['outgoing']['samples']],
            [item['frame_hash'] for item in outgoing],
        )
        self.assertEqual(
            [item['camera_hash'] for item in evidence['incoming']['samples']],
            [item['camera_hash'] for item in incoming],
        )
        self.assertEqual(evidence['incoming']['samples'][0]['fps'], fps(12))
        self.assertEqual(
            [item['time'] for item in evidence['incoming']['samples']],
            [item['time'] for item in incoming],
        )

    def test_reversed_view_reports_reversal_without_identity_finding(self):
        outgoing = [sample(time(0, 1), fps(24), 0, -1), sample(time(1), fps(24), 1, 0)]
        incoming = [
            sample(time(1, 12), fps(12), 2, .5, camera_world=camera(reverse=True)),
            sample(time(1, 6), fps(12), 3, 1.5, camera_world=camera(reverse=True)),
        ]

        result = analyze(outgoing, incoming)

        self.assertEqual(result['status'], 'reversal')
        self.assertNotIn('identity_change', result)

    def test_stationary_and_behind_camera_are_not_reversals(self):
        stationary = [sample(time(frame), fps(24), frame, 0) for frame in (0, 1)]
        moving = [sample(time(frame), fps(24), frame + 2, frame) for frame in (1, 2)]
        behind = [sample(time(frame), fps(24), frame, frame, z=5) for frame in (0, 1)]

        self.assertEqual(analyze(stationary, moving)['status'], 'stationary')
        self.assertEqual(analyze(behind, moving)['status'], 'unprojectable')

    def test_insufficient_evidence_is_distinguished(self):
        one_sample = [sample(time(0, 1), fps(24), 0, 0)]

        self.assertEqual(analyze(one_sample, one_sample)['status'], 'insufficient_evidence')

    def test_intentional_axis_change_is_scoped_to_subject_and_time(self):
        outgoing = [sample(time(0, 1), fps(24), 0, -1), sample(time(1), fps(24), 1, 0)]
        incoming = [
            sample(time(1, 12), fps(12), 2, .5, camera_world=camera(reverse=True)),
            sample(time(1, 6), fps(12), 3, 1.5, camera_world=camera(reverse=True)),
        ]
        permitted = {'subject_id': 'hero', 'scope': {'start': time(0, 1), 'end': time(1, 5)}}
        unrelated_cut = {'subject_id': 'hero', 'scope': {'start': time(1, 2), 'end': time(1, 1)}}

        self.assertEqual(
            analyze(outgoing, incoming, intentional_axis_changes=[permitted])['status'],
            'intentional_axis_change',
        )
        self.assertEqual(
            analyze(outgoing, incoming, intentional_axis_changes=[unrelated_cut])['status'],
            'reversal',
        )
        wrong_subject = {'subject_id': 'other', 'scope': permitted['scope']}
        self.assertEqual(
            analyze(outgoing, incoming, intentional_axis_changes=[wrong_subject])['status'],
            'reversal',
        )


if __name__ == '__main__':
    unittest.main()
