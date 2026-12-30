"""Keep offline bundle coverage in the 3D test gate."""
import unittest

from test_rig_gate import GROUPS


class OfflineBundleGateTests(unittest.TestCase):
    def test_offline_bundle_suite_is_excluded_from_2d_and_registered_in_rig_gate(self):
        filename = 'test_rig_studio_offline_bundle.py'
        excluded_prefixes = (
            'test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_'
        )
        self.assertTrue(filename.startswith(excluded_prefixes))
        self.assertIn(filename, GROUPS['operations-archive'])
