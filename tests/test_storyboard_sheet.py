import base64
import importlib.util
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'storyboard_sheet.py'


class StoryboardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new('RGB', (40, 20), 'red').save(self.root / 'frame.png')
        self.shots = [dict(id=f'shot-{i}', keyframe='frame.png', duration_frames=24,
                           focal_length_mm=35, movement='pan', dialogue='<Hello & goodbye>',
                           action='action ' * 80) for i in range(1, 6)]
        self.manifest = self.root / 'shots.json'
        self.write()

    def write(self):
        self.manifest.write_text(json.dumps({'fps': {'numerator': 24000, 'denominator': 1001},
                                             'shots': self.shots}), encoding='utf-8')

    def test_reader_and_export(self):
        spec = importlib.util.spec_from_file_location('storyboard_sheet', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        panels, fps = module.read_storyboard(self.manifest)
        self.assertEqual(fps, Fraction(24000, 1001))
        self.assertEqual([p.id for p in panels], [s['id'] for s in self.shots])
        self.assertIs(type(panels[0].duration_frames), int)
        out = self.root / 'output'
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(out), '--layout', '2x2'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        text = (out / 'storyboard.html').read_text(encoding='utf-8')
        self.assertEqual([text.index(s['id']) for s in self.shots], sorted(text.index(s['id']) for s in self.shots))
        self.assertIn('&lt;Hello &amp; goodbye&gt;', text)
        self.assertIn('1.001', text)
        self.assertIn(base64.b64encode((self.root / 'frame.png').read_bytes()).decode(), text)
        self.assertIn('@media print', text)
        for layout in ('3x2', '3x3'):
            target = self.root / layout
            subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(target), '--layout', layout], check=True)
            self.assertEqual(len(list(target.glob('page-*.png'))), 1)

    def test_escape_and_symlink(self):
        outside = self.root.parent / (self.root.name + '-outside.png')
        Image.new('RGB', (1, 1)).save(outside)
        self.addCleanup(outside.unlink, missing_ok=True)
        for path in ('../' + outside.name, 'link.png'):
            if path == 'link.png':
                try:
                    (self.root / path).symlink_to(outside)
                except (OSError, NotImplementedError):
                    continue
            self.shots[0]['keyframe'] = path
            self.write()
            proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(self.root / 'out')], capture_output=True)
            self.assertNotEqual(proc.returncode, 0)

    def test_invalid_records(self):
        for field, value in [('duration_frames', True), ('keyframe', '/tmp/frame.png'), ('focal_length_mm', -1), ('dialogue', 'x' * 5000)]:
            old = self.shots[0][field]
            self.shots[0][field] = value
            self.write()
            result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(self.root / 'out')], capture_output=True)
            self.assertNotEqual(result.returncode, 0, field)
            self.shots[0][field] = old

if __name__ == '__main__':
    unittest.main()
