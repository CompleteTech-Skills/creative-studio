"""Offline stereo packing and linear-light anaglyph contract."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_stereo_pack as stereo


class StereoPackTests(unittest.TestCase):
    def setUp(self):
        self.left = Image.new('RGB', (4, 2))
        self.right = Image.new('RGB', (4, 2))
        self.left.putdata([(10+i, 20+i, 30+i) for i in range(8)])
        self.right.putdata([(100+i, 110+i, 120+i) for i in range(8)])

    def test_full_layouts_order_and_seams(self):
        for mode, size, offset in [('sbs', (8, 2), (4, 0)), ('tb', (4, 4), (0, 2))]:
            for order in ('left-first', 'right-first'):
                with self.subTest(mode=mode, order=order):
                    first, second = (self.left, self.right) if order == 'left-first' else (self.right, self.left)
                    result = stereo.pack(self.left, self.right, mode=mode, order=order)
                    self.assertEqual(result.size, size)
                    for y in range(2):
                        for x in range(4):
                            self.assertEqual(result.getpixel((x,y)), first.getpixel((x,y)))
                            self.assertEqual(result.getpixel((x+offset[0],y+offset[1])), second.getpixel((x,y)))

    def test_half_layouts_and_axis_validation(self):
        for mode, size in [('sbs', (4, 2)), ('tb', (4, 2))]:
            result = stereo.pack(self.left, self.right, mode=mode, half=True)
            self.assertEqual(result.size, size)
            axis_size = (2, 2) if mode == 'sbs' else (4, 1)
            first = self.left.resize(axis_size, Image.Resampling.BOX)
            second = self.right.resize(axis_size, Image.Resampling.BOX)
            for y in range(2):
                for x in range(4):
                    if mode == 'sbs':
                        expected = first.getpixel((x, y)) if x < 2 else second.getpixel((x-2, y))
                    else:
                        expected = first.getpixel((x, y)) if y < 1 else second.getpixel((x, y-1))
                    self.assertEqual(result.getpixel((x, y)), expected)
        for mode, size in [('sbs', (3, 2)), ('tb', (4, 3))]:
            with self.assertRaises(ValueError):
                stereo.pack(Image.new('RGB', size), Image.new('RGB', size), mode=mode, half=True)

    def test_reject_invalid_inputs_and_aggregate_budget(self):
        for kwargs in ({'mode':'bad'}, {'mode':'sbs','order':'bad'}, {'mode':'anaglyph_dubois','half':True}):
            with self.assertRaises(ValueError): stereo.pack(self.left, self.right, **kwargs)
        with self.assertRaises(ValueError): stereo.pack(self.left, Image.new('RGB', (2,2)), mode='sbs')
        with self.assertRaises(ValueError): stereo.pack(self.left, Image.new('RGBA', (4,2)), mode='sbs')
        with patch.object(stereo, 'MAX_TOTAL_PIXELS', 31):
            with self.assertRaises(ValueError): stereo.pack(self.left, self.right, mode='sbs')

    def test_identical_grays(self):
        for v in range(256):
            image = Image.new('RGB', (1,1), (v,v,v))
            pixel = stereo.pack(image, image, mode='anaglyph_dubois').getpixel((0,0))
            self.assertLessEqual(max(pixel)-min(pixel), 2)
            self.assertTrue(all(abs(c-v) <= 2 for c in pixel))

    def test_saturated_colors_match_independent_matrix(self):
        left_m = ((.456100,.500484,.176381),(-.040082,-.037824,-.015759),(-.015216,-.020597,-.005469))
        right_m = ((-.043470,-.087939,-.001555),(.378476,.733640,-.018450),(-.072153,-.112961,1.226400))
        def decode(n):
            x=n/255
            return x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4
        def encode(x):
            x = max(0, min(1, x))
            return round(255*(12.92*x if x <= .0031308 else 1.055*x**(1/2.4)-.055))
        for left, right in [((255,0,0),(0,255,255)), ((0,255,0),(255,0,255)), ((30,220,245),(240,30,0)), ((255,255,255),(0,0,0))]:
            a,b = list(map(decode,left)),list(map(decode,right))
            expected = tuple(encode(sum(left_m[i][j]*a[j]+right_m[i][j]*b[j] for j in range(3))) for i in range(3))
            actual = stereo.pack(Image.new('RGB',(1,1),left),Image.new('RGB',(1,1),right),mode='anaglyph_dubois').getpixel((0,0))
            self.assertEqual(actual, expected)


if __name__ == '__main__': unittest.main()
