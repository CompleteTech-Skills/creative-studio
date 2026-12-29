"""Keep the traced SVG acceptance test in both 2D gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import test_rig_gate
import verify_public_delivery


class SvgDiscoveryTests(unittest.TestCase):
    def test_traced_svg_acceptance_is_selected_by_both_2d_gates(self):
        filename = 'test_vector_svg_acceptance.py'
        self.assertIn(filename, verify_public_delivery.regression_modules('2d'))
        patterns = []
        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
                patch.object(unittest.defaultTestLoader, 'discover',
                             side_effect=lambda *args, **kwargs: patterns.append(kwargs['pattern']) or unittest.TestSuite()), \
                patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
            self.assertEqual(test_rig_gate.main(), 0)
        self.assertIn(filename, patterns)


if __name__ == '__main__':
    unittest.main()
