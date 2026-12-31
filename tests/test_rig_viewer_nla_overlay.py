"""Run the standalone rig viewer motion arc tests without a browser or GPU."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
NODE_TEST = ROOT / 'tests' / 'rig_viewer_motion_arcs.mjs'
NODE = shutil.which('node')


class RigViewerMotionArcTests(unittest.TestCase):
    @unittest.skipUnless(NODE, 'Node is unavailable')
    def test_motion_arc_module(self):
        result = subprocess.run(
            [NODE, '--experimental-default-type=module', str(NODE_TEST)],
            cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
