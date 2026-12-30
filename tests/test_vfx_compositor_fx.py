"""In-memory linear compositing contracts; NumPy is an optional dependency."""
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class ImportTests(unittest.TestCase):
    def test_import_does_not_load_numpy(self):
        code = "import sys; import vfx_compositor_fx; assert 'numpy' not in sys.modules"
        subprocess.run([sys.executable, '-S', '-c', code], check=True,
                       env={**__import__('os').environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')})


    def test_caustics_scale_units_are_documented(self):
        import vfx_compositor_fx as fx
        self.assertIn("radians per world unit", fx.apply_caustics_overlay.__doc__)
