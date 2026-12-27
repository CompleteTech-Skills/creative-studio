import sys
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sprite2d_relight as relight


def strip(pixels):
    image = Image.new('RGBA', (len(pixels), 1))
    image.putdata(pixels)
    return image


class PaletteTests(unittest.TestCase):
    def test_exact_alpha_transparency_and_no_cascade(self):
        image = strip([(255, 0, 0, 128), (0, 255, 0, 255), (2, 3, 4, 0), (4, 5, 6, 42)])
        swapped = relight.palette_swap(image, {'#ff0000': '#00ff00', '#00ff00': '#0000ff'})
        self.assertEqual([swapped.getpixel((x, 0)) for x in range(4)], [(0, 255, 0, 128), (0, 0, 255, 255), (0, 0, 0, 0), (4, 5, 6, 42)])
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 128))

    def test_nearest_tie_uses_lowest_source_color_independent_of_order(self):
        image = strip([(1, 0, 0, 127)])
        pairs = [('#020000', '#ffffff'), ('#000000', '#123456')]
        for mapping in (dict(pairs), dict(reversed(pairs))):
            self.assertEqual(relight.palette_swap(image, mapping, mode='nearest').getpixel((0, 0)), (18, 52, 86, 127))

    def test_malformed_palettes(self):
        image = strip([(0, 0, 0, 255)])
        for palette in ({}, {'red': '#ffffff'}, {'#000000': '#fff'}, {'#000000': 2},
                        {'#abcdef': '#000000', '#ABCDEF': '#ffffff'}, []):
            with self.subTest(palette=palette), self.assertRaises(ValueError):
                relight.palette_swap(image, palette)
        with self.assertRaises(ValueError):
            relight.palette_swap(image, {'#000000': '#ffffff'}, mode='bad')


class LightingTests(unittest.TestCase):
    def test_hand_painted_hemisphere_reverses_with_light(self):
        albedo = strip([(160, 120, 80, 255)] * 3 + [(99, 88, 77, 0)])
        # Left, front and right hemisphere normals; +X is right, +Z faces viewer.
        normals = strip([(38, 128, 218, 255), (128, 128, 255, 255),
                         (218, 128, 218, 255), (128, 128, 255, 0)])
        right = relight.relight(albedo, normals, (1, 0, 0), highlight=0)
        left = relight.relight(albedo, normals, (-1, 0, 0), highlight=0)
        self.assertGreater(right.getpixel((2, 0))[0], right.getpixel((0, 0))[0])
        self.assertGreater(left.getpixel((0, 0))[0], left.getpixel((2, 0))[0])
        self.assertEqual(right.getpixel((3, 0)), (0, 0, 0, 0))
        self.assertEqual(right.tobytes(), relight.relight(albedo, normals, (1, 0, 0), highlight=0).tobytes())

    def test_neutral_normal_ambient_highlight_and_half_alpha(self):
        albedo = strip([(100, 100, 100, 128), (100, 100, 100, 255)])
        normal = strip([(128, 128, 255, 0)] * 2)
        dark = relight.relight(albedo, normal, (0, 0, -1), ambient=(0.2, 0.1, 0), highlight=1)
        self.assertEqual(dark.getpixel((0, 0)), (20, 10, 0, 128))
        bright = relight.relight(albedo, normal, (0, 0, 1), ambient=(0, 0, 0), highlight=1)
        self.assertEqual(bright.getpixel((0, 0)), (255, 255, 255, 128))
        self.assertEqual(bright.getpixel((1, 0)), (255, 255, 255, 255))

    def test_toon_levels_and_bounded_highlight(self):
        albedo = strip([(100, 100, 100, 255)] * 3)
        normals = strip([(255, 128, 128, 255), (218, 128, 218, 255), (128, 128, 255, 255)])
        result = relight.relight(albedo, normals, (0, 0, 1), ramp=(0.1, 0.4, 0.8),
                                 ambient=(0, 0, 0), highlight=0)
        self.assertEqual([result.getpixel((x, 0))[0] for x in range(3)], [10, 80, 80])
        result = relight.relight(albedo, normals, (0, 0, 1), ramp=(1,),
                                 ambient=(1, 1, 1), highlight=1)
        self.assertEqual(result.getpixel((2, 0)), (255, 255, 255, 255))

    def test_invalid_inputs(self):
        image = strip([(128, 128, 255, 255)])
        with self.assertRaises(ValueError):
            relight.relight(image, Image.new('RGBA', (2, 1)), (0, 0, 1))
        for light in ((0, 0, 0), (float('nan'), 0, 1), (1, 2), (float('inf'), 0, 1)):
            with self.subTest(light=light), self.assertRaises(ValueError):
                relight.relight(image, image, light)
        for kwargs in ({'highlight': 1.1}, {'ambient': (0, -1, 0)}, {'ramp': ()}, {'ramp': (0.5, 0.4)}, {'shininess': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                relight.relight(image, image, (0, 0, 1), **kwargs)


class PillowCompatibilityTests(unittest.TestCase):
    def test_operations_when_flattened_data_is_unavailable(self):
        image = strip([(100, 0, 0, 128), (7, 8, 9, 0)])
        normals = strip([(128, 128, 255, 255)] * 2)
        with patch.object(Image.Image, 'get_flattened_data', new_callable=PropertyMock,
                          side_effect=AttributeError, create=True):
            swapped = relight.palette_swap(image, {'#640000': '#008000'})
            lit = relight.relight(image, normals, (0, 0, 1), ramp=(1,),
                                  ambient=(0, 0, 0), highlight=0)
        self.assertEqual([swapped.getpixel((x, 0)) for x in range(2)],
                         [(0, 128, 0, 128), (0, 0, 0, 0)])
        self.assertEqual([lit.getpixel((x, 0)) for x in range(2)],
                         [(100, 0, 0, 128), (0, 0, 0, 0)])


if __name__ == '__main__':
    unittest.main()
