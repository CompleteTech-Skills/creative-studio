"""Keep the mixed-alpha regression in the dependency-equipped LookDev gate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import test_rig_gate
import verify_public_delivery


class MixedAlphaDiscoveryTests(unittest.TestCase):
    def test_mixed_alpha_runs_in_lookdev_not_2d(self):
        name = 'test_rig_lookdev_texture_png_mixed_alpha_roundtrip.py'
        old_name = 'test_texture_png_mixed_alpha_roundtrip.py'
        tests = ROOT / 'tests'
        self.assertIn(name, [path.name for path in tests.glob('*lookdev*py')])
        self.assertNotIn(old_name, [path.name for path in tests.glob('test_*.py')])
        self.assertNotIn(name, verify_public_delivery.regression_modules('2d'))
        self.assertIn(name, verify_public_delivery.regression_modules('all'))

        discovered = []
        def discover(directory, pattern):
            discovered.append(pattern)
            return unittest.TestSuite()

        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
                patch.object(unittest.defaultTestLoader, 'discover', side_effect=discover), \
                patch.object(unittest.TextTestRunner, 'run') as run:
            run.return_value.wasSuccessful.return_value = True
            self.assertEqual(test_rig_gate.main(), 0)
        self.assertNotIn(name, discovered)
        self.assertNotIn(old_name, discovered)


if __name__ == '__main__':
    unittest.main()
