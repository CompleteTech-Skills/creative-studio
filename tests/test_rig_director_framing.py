"""Native per-frame Camera3D framing checks for the Director fixture."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from director_assets import _generate_assets
from director_scene import (SAMPLES, evaluate_frame, scene_document,
                            validate_framing, validate_visibility)
from rig_errors import RigError
from rig_import import load_character_model
from rig_models import load_rig
from director_scene import author_clip


class DirectorFramingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        (cls.root / 'assets').mkdir()
        _generate_assets(cls.root / 'assets', seed=0)
        cls.rigs = {actor: load_rig(cls.root / 'assets' / ('rig-' + actor))
                    for actor in ('aster', 'moss')}
        for actor, rig in cls.rigs.items():
            author_clip(rig, actor)
        cls.key_geometry = load_character_model(cls.root / 'assets/access-key.glb').geometry

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_displayed_frames_and_shuffled_order_have_same_tightest_framing(self):
        scene = scene_document()
        forward = validate_framing(self.rigs, scene, self.key_geometry)
        shuffled = validate_framing(self.rigs, scene, self.key_geometry,
                                    frames=list(reversed(range(120))))
        self.assertEqual(forward['frames_checked'], 120)
        self.assertEqual(shuffled, forward)
        self.assertIn(forward['tightest']['object'], ('aster', 'moss', 'key'))
        self.assertIn(forward['tightest']['plane'],
                      ('left', 'right', 'top', 'bottom', 'near', 'far'))
        self.assertGreaterEqual(forward['tightest']['margin_m'], 0.)

    def test_sampled_visibility_report_keeps_robot_entries_and_adds_transformed_key(self):
        scene = scene_document()
        sample = evaluate_frame(self.rigs, scene, 72)
        report = validate_visibility(sample, self.key_geometry)
        self.assertEqual(report['frame'], 72)
        self.assertEqual(report['camera'], 'investigation')
        self.assertEqual(set(report['robots']), {'aster', 'moss'})
        self.assertIn('key', report)
        self.assertIn('minimum', report['robots']['aster'])
        self.assertIn('maximum', report['key'])

    def test_key_mesh_beyond_far_clip_is_rejected(self):
        scene = scene_document()
        sample = evaluate_frame(self.rigs, scene, 72)
        camera_world = np.asarray(sample['nodes'][sample['camera']]['world_matrix'])
        sample['key_matrix'] = (camera_world @ np.array(
            [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., -101.],
             [0., 0., 0., 1.]])).tolist()
        with self.assertRaisesRegex(RigError, 'camera|clip|framing|visibility'):
            validate_visibility(sample, self.key_geometry)

    def test_between_sample_robot_clipping_is_found_by_streaming_all_frames(self):
        scene = scene_document()
        sampled = [validate_visibility(evaluate_frame(self.rigs, scene, frame), self.key_geometry)
                   for frame in SAMPLES]
        self.assertEqual(len(sampled), len(SAMPLES))
        original = evaluate_frame

        def clipped_frame(rigs, current_scene, frame, **options):
            sample = original(rigs, current_scene, frame, **options)
            if frame == 37:
                for mesh in sample['actors']['aster']['vertices'].values():
                    for vertex in mesh:
                        vertex[0] += 20.
            return sample

        with self.assertRaisesRegex(RigError, 'camera|clip|framing|visibility'):
            with patch('director_scene.evaluate_frame', side_effect=clipped_frame):
                validate_framing(self.rigs, scene, self.key_geometry)


if __name__ == '__main__':
    unittest.main()
