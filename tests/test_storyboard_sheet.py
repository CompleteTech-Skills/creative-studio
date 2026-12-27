import base64
import importlib.util
import json
import os
from fractions import Fraction
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
        spec = importlib.util.spec_from_file_location('storyboard_sheet', SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.module
        spec.loader.exec_module(self.module)
        self.addCleanup(sys.modules.pop, spec.name, None)

    def parse(self):
        data = self.manifest.read_bytes()
        png = (self.root / 'frame.png').read_bytes()
        with mock.patch.object(self.module, '_read_regular', return_value=png):
            return self.module._read_storyboard_data(data, None)

    def write(self):
        self.manifest.write_text(json.dumps({'fps': {'numerator': 24000, 'denominator': 1001},
                                             'shots': self.shots}), encoding='utf-8')

    def test_reader_and_export(self):
        module = self.module
        panels, fps = self.parse()
        self.assertEqual(fps, Fraction(24000, 1001))
        self.assertEqual([p.id for p in panels], [s['id'] for s in self.shots])
        self.assertIs(type(panels[0].duration_frames), int)
        out = self.root / 'output'
        module.export(panels, fps, out, '2x2')
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        text = (out / 'storyboard.html').read_text(encoding='utf-8')
        self.assertEqual([text.index(s['id']) for s in self.shots], sorted(text.index(s['id']) for s in self.shots))
        self.assertIn('&lt;Hello &amp; goodbye&gt;', text)
        self.assertIn('1.001', text)
        self.assertIn(base64.b64encode((self.root / 'frame.png').read_bytes()).decode(), text)
        self.assertIn('@media print', text)
        for layout in ('3x2', '3x3'):
            target = self.root / layout
            module.export(panels, fps, target, layout)
            self.assertEqual(len(list(target.glob('page-*.png'))), 1)

    def test_file_access_or_explicit_refusal(self):
        supported = (all(hasattr(os, name) for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK'))
                     and os.open in os.supports_dir_fd)
        if supported:
            panels, fps = self.module.read_storyboard(self.manifest)
            self.assertEqual((len(panels), fps), (5, Fraction(24000, 1001)))
            out = self.root / 'cli-output'
            result = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest), str(out)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out / 'storyboard.html').is_file())
        else:
            with self.assertRaisesRegex(ValueError, 'secure input file access is not supported'):
                self.module.read_storyboard(self.manifest)
        with mock.patch.object(self.module.os, 'supports_dir_fd', set()):
            with self.assertRaisesRegex(ValueError, 'secure input file access is not supported'):
                self.module.read_storyboard(self.manifest)

    def test_escape_and_symlink(self):
        for path in ('../outside.png', 'C:\\outside.png', '/outside.png'):
            with self.subTest(path=path):
                self.shots[0]['keyframe'] = path
                self.write()
                with self.assertRaisesRegex(ValueError, 'within the input root'):
                    self.parse()
        with mock.patch.object(self.module, 'Path', PureWindowsPath):
            with self.assertRaisesRegex(ValueError, 'within the input root'):
                self.module._keyframe(None, '/outside.png')
        supported = (hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd)
        if supported:
            outside = self.root.parent / (self.root.name + '-outside.png')
            Image.new('RGB', (1, 1)).save(outside)
            self.addCleanup(outside.unlink, missing_ok=True)
            (self.root / 'link.png').symlink_to(outside)
            self.shots[0]['keyframe'] = 'link.png'
            self.write()
            with self.assertRaises((OSError, ValueError)):
                self.module.read_storyboard(self.manifest)

    def test_unsupported_caption_rejected_before_output(self):
        for field in ('id', 'movement', 'dialogue', 'action'):
            with self.subTest(field=field):
                old = self.shots[0][field]
                self.shots[0][field] = 'こんにちは'
                self.write()
                panels, fps = self.parse()
                out = self.root / 'unicode-output'
                with self.assertRaisesRegex(ValueError, 'unsupported'):
                    self.module.export(panels, fps, out, '2x2')
                self.assertFalse(out.exists())
                self.shots[0][field] = old

    def test_later_oversized_page_allows_retry(self):
        self.shots[4]['action'] = '\n' * 500
        self.write()
        panels, fps = self.parse()
        out = self.root / 'retry-output'
        with self.assertRaisesRegex(ValueError, 'page exceeds the output pixel limit'):
            self.module.export(panels, fps, out, '2x2')
        self.assertFalse(out.exists())
        self.shots[4]['action'] = 'fixed'
        self.write()
        panels, fps = self.parse()
        self.module.export(panels, fps, out, '2x2')
        self.assertEqual(len(list(out.glob('page-*.png'))), 2)
        self.assertTrue((out / 'storyboard.html').is_file())

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFOs require POSIX')
    def test_fifo_inputs_do_not_block(self):
        fifo = self.root / 'pipe.png'
        os.mkfifo(fifo)
        self.shots[0]['keyframe'] = fifo.name
        self.write()
        for manifest in (self.manifest, fifo):
            with self.subTest(manifest=manifest.name):
                result = subprocess.run([sys.executable, str(SCRIPT), str(manifest), str(self.root / 'out')],
                                        capture_output=True, text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('regular file', result.stderr)
                self.assertFalse((self.root / 'out').exists())

    @unittest.skipUnless(hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd,
                         'secure descriptor-relative opens require POSIX')
    def test_replacement_with_symlink_is_rejected(self):
        spec = importlib.util.spec_from_file_location('storyboard_sheet_race', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        outside = self.root.parent / (self.root.name + '-outside')
        outside.mkdir()
        self.addCleanup(outside.rmdir)
        self.addCleanup(lambda: (outside / 'frame.png').unlink(missing_ok=True))
        Image.new('RGB', (1, 1)).save(outside / 'frame.png')
        nested = self.root / 'valid'
        nested.mkdir()
        Image.new('RGB', (1, 1)).save(nested / 'frame.png')
        self.shots[0]['keyframe'] = 'valid/frame.png'
        self.write()
        self.assertEqual(len(module.read_storyboard(self.manifest)[0]), len(self.shots))
        for parent in (False, True):
            with self.subTest(parent=parent):
                folder = self.root / ('nested' if parent else 'direct')
                folder.mkdir()
                frame = folder / 'frame.png'
                Image.new('RGB', (1, 1)).save(frame)
                self.shots[0]['keyframe'] = f'{folder.name}/frame.png'
                self.write()
                original = module._read_regular
                def replace_before_open(root_fd, parts, limit):
                    if len(parts) > 1:
                        if parent:
                            frame.unlink()
                            folder.rmdir()
                            folder.symlink_to(outside, target_is_directory=True)
                        else:
                            frame.unlink()
                            frame.symlink_to(outside / 'frame.png')
                    return original(root_fd, parts, limit)
                with mock.patch.object(module, '_read_regular', side_effect=replace_before_open):
                    with self.assertRaises((OSError, ValueError)):
                        module.read_storyboard(self.manifest)

    def test_invalid_records(self):
        for field, value, message in [('duration_frames', True, 'duration_frames'),
                                      ('keyframe', '/tmp/frame.png', 'input root'),
                                      ('focal_length_mm', -1, 'focal_length_mm'),
                                      ('dialogue', 'x' * 5000, 'dialogue')]:
            with self.subTest(field=field):
                old = self.shots[0][field]
                self.shots[0][field] = value
                self.write()
                with self.assertRaisesRegex(ValueError, message):
                    self.parse()
                self.shots[0][field] = old

if __name__ == '__main__':
    unittest.main()
