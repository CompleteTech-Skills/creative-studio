"""Node-backed tests for the accessible parametric viewer controls."""

from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class StudioParamControlsTests(unittest.TestCase):
    def test_browser_control_contract(self):
        node = shutil.which('node') or shutil.which('nodejs')
        if node is None:
            self.skipTest('Parametric viewer control tests require Node.js')

        result = subprocess.run(
            [node, '--experimental-default-type=module', str(ROOT / 'tests' / 'rig_viewer_parametric.mjs')],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
