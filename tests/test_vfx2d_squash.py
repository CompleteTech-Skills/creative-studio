import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx2d_squash import squash

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


@unittest.skipIf(Image is None, 'Pillow is not installed')
class SquashTests(unittest.TestCase):
    def sprite(self):
        image = Image.new('RGBA', (120, 110), (255, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((40, 30, 79, 79), fill=(0, 80, 240, 255))
        return image

    def test_squash_preserves_area_and_ground(self):
        image = self.sprite()
        result = squash(image, .8, pivot_xy=(60, 80))
        alpha = result.getchannel('A')
        box = alpha.point(lambda a: 255 if a >= 128 else 0).getbbox()
        width, height = box[2] - box[0], box[3] - box[1]
        self.assertEqual(result.size, image.size)
        self.assertEqual(result.mode, 'RGBA')
        self.assertEqual((width, height, box[3]), (50, 40, 80))
        self.assertLessEqual(abs(sum(alpha.tobytes()) / 255 / 2000 - 1), .02)
        self.assertEqual(image.getpixel((40, 30)), (0, 80, 240, 255))
        for r, g, b, a in result.get_flattened_data():
            if a:
                self.assertEqual(r, 0)
                if a >= 32:
                    self.assertGreaterEqual(b, 235)

    def test_identity_preserves_all_bytes_including_transparent_color(self):
        image = self.sprite()
        result = squash(image, 1, shear_x=0, pivot_xy=(60.5, 80.25))
        self.assertEqual(result.tobytes(), image.tobytes())
        self.assertIsNot(result, image)

    def test_shear_and_pivot(self):
        image = Image.new('RGBA', (40, 40))
        ImageDraw.Draw(image).rectangle((18, 10, 21, 29), fill='white')
        result = squash(image, 1, shear_x=.5, pivot_xy=(20, 30))
        self.assertGreater(result.getpixel((12, 15))[3], 128)
        self.assertGreater(result.getpixel((19, 29))[3], 128)
        self.assertEqual(result.getpixel((20, 15))[3], 0)

    def test_canvas_clips_transformed_content(self):
        small = Image.new('RGBA', (20, 20), (0, 0, 0, 0))
        ImageDraw.Draw(small).rectangle((2, 5, 17, 14), fill='white')
        large = Image.new('RGBA', (60, 60), (0, 0, 0, 0))
        large.paste(small, (20, 20))
        clipped = squash(small, .5, pivot_xy=(10, 15))
        reference = squash(large, .5, pivot_xy=(30, 35)).crop((20, 20, 40, 40))
        self.assertEqual(clipped.tobytes(), reference.tobytes())
        self.assertGreater(clipped.getpixel((0, 12))[3], 0)

    def test_rejects_invalid_parameters(self):
        image = self.sprite()
        for factor in (0, -1, math.inf, -math.inf, math.nan, True, '1', 10**400):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                squash(image, factor, pivot_xy=(60, 80))
        for shear in (math.inf, math.nan, True, '1'):
            with self.subTest(shear=shear), self.assertRaises(ValueError):
                squash(image, .8, shear_x=shear, pivot_xy=(60, 80))
        for pivot in ((math.inf, 1), (1, math.nan), (1,), None, ('1', 2)):
            with self.subTest(pivot=pivot), self.assertRaises(ValueError):
                squash(image, .8, pivot_xy=pivot)
        with self.assertRaises(ValueError):
            squash(image.convert('RGB'), .8, pivot_xy=(60, 80))


class ImportTests(unittest.TestCase):
    def test_import_without_pillow_or_numerical_packages(self):
        code = "import sys; sys.modules.update({x: None for x in ('PIL', 'numpy', 'scipy')}); import vfx2d_squash"
        result = subprocess.run([sys.executable, '-c', code], env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
