"""The strict delivery suite must not skip compositor tests without NumPy."""
from pathlib import Path
import subprocess
import sys
import unittest


class DeliveryTests(unittest.TestCase):
    def test_compositor_suite_without_site_packages_has_no_skips(self):
        tests = Path(__file__).resolve().parent
        code = '''\
import sys, unittest
suite = unittest.defaultTestLoader.discover(sys.argv[1], pattern='test_vfx_compositor_fx.py')
result = unittest.TextTestRunner().run(suite)
sys.exit(not result.wasSuccessful() or bool(result.skipped) or result.testsRun == 0)
'''
        subprocess.run([sys.executable, '-S', '-c', code, str(tests)], check=True)
