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
        self.assertIn('test_rig_continuity_landmark_distance_geometry.py', GROUPS['interoperability'])
        self.assertIn('test_rig_studio_pack_measurements.py', GROUPS['studio-pack'])
        self.assertIn('test_rig_offline_bundle_gate.py', GROUPS['operations-archive'])
