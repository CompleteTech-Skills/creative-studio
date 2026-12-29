"""Numerical alpha-over checks in scene-linear space."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite, MAX_PIXELS
from cinematics3d_contracts import default_effect
from rig_errors import RigError


class AlphaTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('alpha-composite', 'over')

    def run_over(self, fg, bg, matte, alpha='straight', output='straight'):
        return composite(fg, bg, matte, self.effect, alpha=alpha, output_alpha=output)

    def assertPixel(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b)

    def test_half_transparent_layers_and_hdr(self):
        result = self.run_over([[[4, 0, 0, .5]]], [[[0, 2, 0, .5]]], [[1]])
        self.assertPixel(result[0][0], [8/3, 2/3, 0, .75])
        result = self.run_over([[[4, 0, 0, .5]]], [[[0, 2, 0, .5]]], [[1]], output='premultiplied')
        self.assertPixel(result[0][0], [2, .5, 0, .75])

    def test_matte_opacity_and_transparent_edges(self):
        self.effect['operation']['parameters']['opacity'] = .5
        fg = [[[100, 20, -5, 0], [4, 0, 0, .5], [9, 9, 9, 1]]]
        bg = [[[0, 0, 2, .5], [0, 0, 2, .5], [0, 0, 2, .5]]]
        result = self.run_over(fg, bg, [[1, .5, 0]], output='premultiplied')
        for pixel, expected in zip(result[0], [[0, 0, 1, .5], [.5, 0, .875, .5625], [0, 0, 1, .5]]):
            self.assertPixel(pixel, expected)
        self.assertPixel(self.run_over([[[20, 2, 1, 0]]], [[[3, 4, 5, 0]]], [[1]])[0][0], [0, 0, 0, 0])
        self.assertPixel(self.run_over([[[20, 2, 1, 0]]], [[[3, 4, 5, 0]]], [[1]], alpha='premultiplied')[0][0], [0, 0, 0, 0])

    def test_equivalent_conventions(self):
        self.effect['operation']['parameters']['opacity'] = .7
        straight = self.run_over([[[2, .5, -1, .4]]], [[[.2, 3, .7, .6]]], [[.3]])
        premul = self.run_over([[[.8, .2, -.4, .4]]], [[[.12, 1.8, .42, .6]]], [[.3]], alpha='premultiplied')
        self.assertPixel(straight[0][0], premul[0][0])

    def test_rejects_bad_inputs(self):
        fg, bg, matte = [[[1, 0, 0, .5]]], [[[0, 1, 0, 1]]], [[1]]
        bad_inputs = [([], bg, matte), (fg, [], matte), (fg, bg, [[]]),
                      (fg, bg, [[1, 0]]), ([[[1, 2, 3]]], bg, matte),
                      ([[[1, 2, 3, 1.1]]], bg, matte), (fg, [[[0, 0, 0, -1]]], matte),
                      (fg, bg, [[-0.1]]), (fg, bg, [[1.1]]),
                      ([[[float('nan'), 0, 0, 0]]], bg, matte),
                      (fg, [[[float('inf'), 0, 0, 1]]], matte), (fg, bg, [[float('nan')]]),
                      (fg, bg, [[True]]), ([[[10**1000, 0, 0, 1]]], bg, matte)]
        for args in bad_inputs:
            with self.subTest(args=str(args)[:80]), self.assertRaises(RigError):
                self.run_over(*args)
        for kwargs in [dict(alpha='unknown'), dict(output='unknown')]:
            with self.assertRaises(RigError): self.run_over(fg, bg, matte, **kwargs)
        for change in ('opacity', 'type', 'disabled'):
            effect = deepcopy(self.effect)
            if change == 'opacity': effect['operation']['parameters']['opacity'] = 2
            elif change == 'type': effect = default_effect('exposure', 'other')
            else: effect['enabled'] = False
            with self.assertRaises(RigError): composite(fg, bg, matte, effect, alpha='straight', output_alpha='straight')

    def test_pixel_budget_and_ragged_rows(self):
        with self.assertRaises(RigError):
            self.run_over([[[0, 0, 0, 0]] * (MAX_PIXELS + 1)], [], [])
        with self.assertRaises(RigError):
            self.run_over([[[0, 0, 0, 0]], []], [[[0, 0, 0, 0]], [[0, 0, 0, 0]]], [[1], [1]])


if __name__ == '__main__': unittest.main()
