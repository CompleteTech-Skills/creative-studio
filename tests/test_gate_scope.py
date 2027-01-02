"""Keep NumPy-dependent rig tests out of the 2D compatibility gate."""
import unittest

import test_rig_gate


class GateScopeTests(unittest.TestCase):
    def test_saved_rig_comparison_runs_in_interoperability_gate(self):
        filename = 'test_rig_continuity_rig_comparison.py'
        compatibility = {
            path.name
            for path in (test_rig_gate.ROOT / 'tests').glob('test_*.py')
            if not path.name.startswith((
                'test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_'
            ))
        }
        self.assertNotIn(filename, compatibility)
        self.assertIn(filename, test_rig_gate.GROUPS['interoperability'])

    def test_interoperability_keeps_landmarks_and_rig_comparison(self):
        group = test_rig_gate.GROUPS['interoperability']
        for filename in ('test_rig_continuity_rig_comparison.py',
                         'test_rig_continuity_landmark_distance_geometry.py'):
            with self.subTest(filename=filename):
                self.assertEqual(group.count(filename), 1)
