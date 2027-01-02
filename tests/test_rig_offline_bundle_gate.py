"""Keep offline bundle coverage in the 3D test gate."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from test_rig_gate import GROUPS, compatibility_files


class OfflineBundleGateTests(unittest.TestCase):
    def test_offline_bundle_suite_is_excluded_from_2d_and_registered_in_rig_gate(self):
        filename = 'test_rig_studio_offline_bundle.py'
        self.assertNotIn(filename, compatibility_files())
        self.assertIn(filename, GROUPS['operations-archive'])

    def test_main_gate_suites_survive_merge(self):
        self.assertEqual(GROUPS['interoperability'].count('test_rig_continuity_rig_comparison.py'), 1)
        self.assertEqual(GROUPS['interoperability'].count('test_rig_continuity_landmark_distance_geometry.py'), 1)
        self.assertEqual(GROUPS['schema-math'].count('test_rig_terrain_drainage_confluence_regression.py'), 1)
        self.assertEqual(GROUPS['schema-math'].count('test_rig_camera3d_shifted_orthographic_rays.py'), 1)
        self.assertEqual(GROUPS['schema-math'].count('test_rig_cinematics3d_masked_grade_composite.py'), 1)
        self.assertEqual(GROUPS['studio-pack'].count('test_rig_studio_pack_measurements.py'), 1)
        self.assertEqual(GROUPS['operations-archive'].count('test_rig_offline_bundle_gate.py'), 1)
        self.assertEqual(GROUPS['operations-archive'].count('test_rig_studio_offline_bundle.py'), 1)
        for gate, files in GROUPS.items():
            with self.subTest(gate=gate):
                self.assertEqual(len(files), len(set(files)))
