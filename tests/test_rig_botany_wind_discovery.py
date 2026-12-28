import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class WindDiscoveryTests(unittest.TestCase):
    def test_delivery_discovery_without_checkout_on_path(self):
        root = Path(__file__).resolve().parents[1]
        code = '''\
import sys
import unittest
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "scripts"))
suite = unittest.TestLoader().discover(str(root / "tests"), pattern="test_rig_botany_wind.py")
result = unittest.TextTestRunner().run(suite)
sys.exit(0 if result.wasSuccessful() and result.testsRun > 0 else 1)
'''
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-I', '-c', code, str(root)],
                                    cwd=directory, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
