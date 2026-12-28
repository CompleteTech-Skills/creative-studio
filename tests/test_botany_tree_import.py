"""Check tree tests can be discovered without the checkout on sys.path."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TreeDiscoveryTests(unittest.TestCase):
    def test_discovery_with_isolated_python_path(self):
        tests_dir = Path(__file__).resolve().parent
        code = (
            "import sys, unittest; "
            "suite = unittest.defaultTestLoader.discover(sys.argv[1], pattern='test_botany_tree.py'); "
            "result = unittest.TextTestRunner().run(suite); "
            "sys.exit(not result.wasSuccessful())"
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, '-I', '-c', code, str(tests_dir)],
                cwd=directory, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Ran 4 tests', result.stderr)
