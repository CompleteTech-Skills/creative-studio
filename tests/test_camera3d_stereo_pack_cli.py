"""CLI coverage for file based stereo packing and its preflight checks."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'camera3d_stereo.py'
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_stereo_pack as stereo_pack
import camera3d_stereo as stereo_cli
from rig_errors import RigError


class StereoPackCliTests(unittest.TestCase):
    def run_pack(self, left, right, destination, mode, *options):
        return subprocess.run([sys.executable, str(CLI), 'pack', '--left', str(left), '--right', str(right),
                               '--mode', mode, '--destination', str(destination), *options],
                              capture_output=True, text=True)

    def write_eyes(self, folder, size=(4, 2)):
        left, right = Image.new('RGB', size), Image.new('RGB', size)
        left.putdata([(10 + i, 20 + i, 30 + i) for i in range(size[0] * size[1])])
        right.putdata([(100 + i, 110 + i, 120 + i) for i in range(size[0] * size[1])])
        lp, rp = folder / 'left.png', folder / 'right.png'
        left.save(lp)
        right.save(rp)
        return lp, rp, left, right

    def test_cli_matches_pack_for_all_layouts_and_orders(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lp, rp, left, right = self.write_eyes(folder)
            cases = [('sbs', (), 'left-first'), ('sbs', ('--eye-order', 'right-first'), 'right-first'),
                     ('tb', (), 'left-first'), ('tb', ('--eye-order', 'right-first'), 'right-first'),
                     ('sbs', ('--half-size',), 'left-first'),
                     ('tb', ('--half-size', '--eye-order', 'right-first'), 'right-first'),
                     ('anaglyph_dubois', (), 'left-first')]
            for index, (mode, options, order) in enumerate(cases):
                destination = folder / f'packed-{index}.png'
                with self.subTest(mode=mode, options=options):
                    result = self.run_pack(lp, rp, destination, mode, *options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(destination.is_file())
                    with Image.open(destination) as actual:
                        actual.load()
                        expected = stereo_pack.pack(left, right, mode=mode,
                                                    half='--half-size' in options, order=order)
                        self.assertEqual(actual.format, 'PNG')
                        self.assertEqual(actual.mode, 'RGB')
                        self.assertEqual(actual.size, expected.size)
                        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_identical_gray_anaglyph_stays_achromatic(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image = Image.new('RGB', (3, 2))
            image.putdata([(n, n, n) for n in (0, 32, 80, 128, 200, 255)])
            left, right, destination = folder / 'l.png', folder / 'r.png', folder / 'out.png'
            image.save(left)
            image.save(right)
            result = self.run_pack(left, right, destination, 'anaglyph_dubois')
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(destination) as packed:
                for red, green, blue in packed.get_flattened_data():
                    self.assertLessEqual(max(red, green, blue) - min(red, green, blue), 2)

    def test_rejects_odd_half_axis_mismatched_eyes_existing_output_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lp, rp, _, _ = self.write_eyes(folder, (3, 2))
            out = folder / 'odd.png'
            failed = self.run_pack(lp, rp, out, 'sbs', '--half-size')
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(out.exists())

            other = folder / 'other.png'
            Image.new('RGB', (4, 2)).save(other)
            failed = self.run_pack(lp, other, out, 'tb')
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(out.exists())

            lp, rp, _, _ = self.write_eyes(folder, (4, 2))
            out.write_bytes(b'preserve this output')
            failed = self.run_pack(lp, rp, out, 'sbs')
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(out.read_bytes(), b'preserve this output')

            truncated = folder / 'truncated.png'
            truncated.write_bytes(b'\x89PNG\r\n\x1a\n')
            out.unlink()
            failed = self.run_pack(truncated, rp, out, 'tb')
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(out.exists())
            self.assertNotIn('Traceback', failed.stderr)

    def test_discovery_and_validation_do_not_import_imaging_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'request.json'
            path.write_text('{"schema_version":1,"kind":"pano360-spec","layout":"equirectangular_2_1",'
                            '"width":200,"height":100,"horizon_level_stabilization":true}', encoding='utf-8')
            capabilities = subprocess.run([sys.executable, '-S', str(CLI), 'capabilities'],
                                          capture_output=True, text=True)
            self.assertEqual(capabilities.returncode, 0, capabilities.stderr)
            validation = subprocess.run([sys.executable, '-S', str(CLI), 'validate', '--file', str(path)],
                                        capture_output=True, text=True)
            self.assertEqual(validation.returncode, 0, validation.stderr)

    def test_pixel_and_byte_limits_are_checked_before_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lp, rp, _, _ = self.write_eyes(folder)
            destination = folder / 'out.png'
            checks = ((patch.object(stereo_cli, 'MAX_SIDE', 3),),
                      (patch.object(stereo_cli, 'MAX_FILE_BYTES', 1),),
                      (patch.object(stereo_pack, 'MAX_TOTAL_PIXELS', 1),))
            for (limit_patch,) in checks:
                with self.subTest(limit=limit_patch.attribute), limit_patch, \
                        patch.object(Image.Image, 'load', side_effect=AssertionError('decoded before preflight')):
                    with self.assertRaises(RigError):
                        stereo_cli.pack_images(lp, rp, 'sbs', destination)
                    self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
