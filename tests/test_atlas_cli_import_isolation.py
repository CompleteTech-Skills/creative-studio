"""Exercise the public raster CLIs with optional 3D packages blocked."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from test_2d_import_isolation_ast import FORBIDDEN


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'examples' / 'web-status.json'
BLOCKED_CLI = """
import json
from pathlib import Path
import runpy
import sys

forbidden = set(json.loads(sys.argv[1]))
cached = forbidden.intersection(name.partition('.')[0] for name in sys.modules)
if cached:
    raise SystemExit('Forbidden packages already loaded: ' + ', '.join(sorted(cached)))

attempts = set()


class BlockOptionalImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in forbidden:
            attempts.add(fullname)
            raise ModuleNotFoundError('Optional package is blocked: ' + fullname, name=fullname)


sys.meta_path.insert(0, BlockOptionalImports())
sys.argv = sys.argv[2:]
script = Path(sys.argv[0])
sys.path.insert(0, str(script.parent))
try:
    runpy.run_path(str(script), run_name='__main__')
finally:
    # An entry point can catch ImportError or exit successfully after falling back.
    if attempts:
        raise SystemExit('Forbidden import attempts: ' + ', '.join(sorted(attempts)))
"""


class AtlasCliImportIsolationTests(unittest.TestCase):
    def run_atlas_cli(self, script, *args):
        result = subprocess.run(
            [sys.executable, '-I', '-X', 'utf8', '-c', BLOCKED_CLI, json.dumps(sorted(FORBIDDEN)),
             str(ROOT / 'scripts' / script), *map(str, args)],
            cwd=ROOT, capture_output=True, encoding='utf-8', timeout=30,
        )
        self.assertEqual(result.returncode, 0, f'{script}\n{result.stdout}\n{result.stderr}')
        return result.stdout

    def test_compose_and_validate_source_atlas_without_3d_imports(self):
        profile = json.loads(PROFILE.read_text(encoding='utf-8'))
        layout = profile['layout']
        cell_width, cell_height = layout['cell_width'], layout['cell_height']
        expected_size = (layout['columns'] * cell_width, len(profile['states']) * cell_height)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.png'
            output = Path(directory) / 'atlas.png'
            with Image.new('RGBA', expected_size) as image:
                for row, state in enumerate(profile['states']):
                    for column in range(state['frames']):
                        left, top = column * cell_width, row * cell_height
                        # A 32 x 32 opaque patch clears the 50-pixel minimum with room to spare.
                        image.paste((40, 160, 240, 255),
                                    (left + 16, top + 16, left + 48, top + 48))
                image.save(source)

            self.run_atlas_cli('compose_atlas.py', '--source-atlas', source,
                               '--output', output, '--profile', PROFILE)
            with Image.open(output) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.mode, 'RGBA')
                self.assertEqual(image.size, expected_size)

            result = self.run_atlas_cli('validate_atlas.py', output, '--profile', PROFILE)
            self.assertIs(json.loads(result)['ok'], True, result)
