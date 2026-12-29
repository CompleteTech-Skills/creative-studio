"""Check pixel-art tests can load with the public gate's import paths."""
from pathlib import Path
import subprocess
import sys
import unittest


class PixelArtImportTests(unittest.TestCase):
    def test_import_with_gate_paths_and_no_repository_root(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; "
            "sys.path[:0] = sys.argv[1:]; "
            "import test_bridge_2d3d_pixelart"
        )
        result = subprocess.run(
            [sys.executable, '-I', '-c', code, str(root / 'scripts'), str(root / 'tests')],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
