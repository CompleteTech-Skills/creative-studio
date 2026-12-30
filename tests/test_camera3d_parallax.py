"""Numerical foreground/background motion from evaluated camera samples."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import camera3d_math
import camera3d_parallax


def ref(identifier, kind):
    return dict(id=identifier, version='1.0.0', path=identifier + '.json', sha256='a' * 64, kind=kind)


SCENE = ref('scene', 'scene3d-scene')
CAMERA = ref('camera', 'camera3d-camera')
SHOT = ref('shot', 'camera3d-shot')
RENDER_REF = ref('render', 'camera3d-render')
FPS = dict(numerator=24, denominator=1)


def render(width=100, height=100):
    return dict(schema_version=1, kind='camera3d-render', id='render', version='1.0.0',
                width=width, height=height, pixel_aspect=dict(numerator=1, denominator=1),
                overscan=1, gate_fit='crop', output='png', color_space='linear-srgb',
                transparent=False, max_pixels=width * height)


def optics(projection='perspective', shift_x=0):
    p = dict(type='perspective', focal_length_mm=50, sensor_width_mm=50,
             sensor_height_mm=50, sensor_fit='horizontal', shift_x=shift_x,
             shift_y=0, near_clip_m=.1, far_clip_m=100)
    if projection == 'orthographic':
        p = dict(type='orthographic', orthographic_height_m=10, shift_x=shift_x,
                 shift_y=0, near_clip_m=.1, far_clip_m=100)
    return p


def sample(frame, x=0, *, z=0, projection='perspective', shift_x=0, scene=SCENE,
           shot=SHOT, camera=CAMERA, render_ref=RENDER_REF, yaw=0):
    import numpy as np
    world = np.eye(4)
    world[:3, 3] = [x, 0, z]
    if yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        world[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    projection_data = optics(projection, shift_x)
    render_data = render()
    dof = dict(enabled=False, focus_distance_m=10, f_stop=2.8, aperture_blades=0,
               aperture_rotation_rad=0, anamorphic_ratio=1)
    optical_resource = dict(schema_version=1, kind='camera3d-optics', id='optics',
                            version='1.0.0', projection=projection_data, depth_of_field=dof)
    return dict(schema_version=1, kind='camera3d-evaluated', id='sample', version='1.0.0',
                camera=camera, scene=scene, shot=shot, time=dict(frame=frame, subframe_ticks=0),
                fps=FPS, terminal=False, duration_frames=10, world_matrix=world.tolist(),
                view_matrix=np.linalg.inv(world).tolist(),
                projection_matrix=camera3d_math.projection_matrix(optical_resource, render_data).tolist(),
                projection=projection_data, depth_of_field=dof, render=render_ref, dependencies=[])


class ParallaxTests(unittest.TestCase):
    def measure(self, samples, landmarks, pairs=None, render_settings=None):
        return camera3d_parallax.analyze(samples, render_settings or render(), landmarks, pairs or {})

    def test_lateral_perspective_move_matches_hand_projection_and_parallax(self):
        result = self.measure([sample(0), sample(1, x=1)],
                              {'near': [0, 0, -5], 'far': [0, 0, -10]},
                              {'depth': {'near': 'near', 'far': 'far'}})
        self.assertAlmostEqual(result['tracks']['near'][1]['pixel'][0], 30)
        self.assertAlmostEqual(result['tracks']['far'][1]['pixel'][0], 40)
        self.assertEqual(result['pairs']['depth']['displacement_px'], [-10, 0])
        self.assertEqual(result['pairs']['depth']['translation_displacement_px'], [-10, 0])

    def test_orthographic_translation_moves_near_and_far_equally(self):
        result = self.measure([sample(0, projection='orthographic'),
                               sample(1, x=1, projection='orthographic')],
                              {'near': [0, 0, -2], 'far': [0, 0, -20]},
                              {'depth': {'near': 'near', 'far': 'far'}})
        self.assertAlmostEqual(result['tracks']['near'][1]['pixel'][0], 40)
        self.assertAlmostEqual(result['tracks']['far'][1]['pixel'][0], 40)
        self.assertEqual(result['pairs']['depth']['displacement_px'], [0, 0])

    def test_pure_rotation_has_no_translation_component(self):
        result = self.measure([sample(0), sample(1, yaw=.1)], {'point': [0, 0, -5]})
        point = result['tracks']['point'][1]
        self.assertGreater(abs(point['pixel'][0] - result['tracks']['point'][0]['pixel'][0]), 1)
        self.assertEqual(point['translation_px'], [0, 0])

    def test_shifted_gate_is_respected(self):
        result = self.measure([sample(0, shift_x=.1), sample(1, x=1, shift_x=.1)],
                              {'point': [0, 0, -5]})
        self.assertAlmostEqual(result['tracks']['point'][0]['pixel'][0], 60)
        self.assertAlmostEqual(result['tracks']['point'][1]['pixel'][0], 40)

    def test_near_plane_and_frustum_exclusions_are_per_sample(self):
        result = self.measure([sample(0), sample(1, z=-.1)],
                              {'crossing': [0, 0, -.15], 'outside': [100, 0, -5]})
        self.assertTrue(result['tracks']['crossing'][0]['visible'])
        self.assertFalse(result['tracks']['crossing'][1]['visible'])
        self.assertEqual(result['tracks']['crossing'][1]['exclusion'], 'near_clip')
        self.assertFalse(result['tracks']['outside'][0]['visible'])
        self.assertEqual(result['tracks']['outside'][0]['exclusion'], 'outside_frustum')

    def test_identity_order_and_sample_bound(self):
        a, b = sample(0), sample(1)
        invalid = ([b, a], [a, sample(1, scene=ref('other', 'scene3d-scene'))],
                   [a, sample(1, shot=ref('other', 'camera3d-shot'))],
                   [a, sample(1, render_ref=ref('other', 'camera3d-render'))])
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.measure(values, {'point': [0, 0, -5]})
        with self.assertRaises(ValueError):
            self.measure([a] * 257, {'point': [0, 0, -5]})

    def test_names_pairs_and_render_identity_are_validated(self):
        with self.assertRaises(ValueError):
            self.measure([sample(0)], {'same': [0, 0, -2], 'SAME': [1, 0, -2]})
        with self.assertRaises(ValueError):
            self.measure([sample(0)], {'near': [0, 0, -2]},
                         {'depth': {'near': 'near', 'far': 'absent'}})
        with self.assertRaises(ValueError):
            self.measure([sample(0)], {'point': [0, 0, -2]}, render_settings=render(101, 100))


if __name__ == '__main__':
    unittest.main()
