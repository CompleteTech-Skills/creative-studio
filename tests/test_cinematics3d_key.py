"""Numerical chroma-key coverage and scene-linear composite checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite
from cinematics3d_contracts import default_effect
from cinematics3d_key import apply_key
from rig_errors import RigError


class ChromaKeyTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('chroma-key', 'key-test')
        self.effect['operation']['parameters'].update(tolerance=.2, spill=1)

    def key(self, image, color=(0, 1, 0), effect=None, alpha='straight'):
        return apply_key(image, self.effect if effect is None else effect, color, alpha=alpha)

    def assertPixel(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=6)

    def composite(self, image, matte, plate, alpha='straight'):
        return composite(image, plate, matte,
                         default_effect('alpha-composite', 'over'),
                         alpha=alpha, output_alpha='straight')

    def test_green_and_blue_exact_key_matches_have_zero_coverage(self):
        green = [[[0, 1, 0, 1], [1, 0, 0, 1]]]
        matte, foreground = self.key(green, (0, 1, 0))
        self.assertEqual(matte[0][0], 0)
        self.assertEqual(matte[0][1], 1)
        self.assertEqual(foreground[0][0][3], 1)
        blue = [[[0, 0, 1, 1], [1, 1, 0, 1]]]
        blue_matte, _ = self.key(blue, (0, 0, 1))
        self.assertEqual(blue_matte[0], [0, 1])

    def test_source_opacity_is_preserved_and_composite_does_not_double_matte(self):
        source = [[[0, 1, 0, .5], [1, 0, 0, .5]]]
        matte, foreground = self.key(source)
        self.assertEqual(foreground[0][0][3], .5)
        self.assertEqual(foreground[0][1][3], .5)
        out = self.composite(foreground, matte, [[[0, 0, 1, 1], [0, 0, 1, 1]]])
        self.assertPixel(out[0][0], [0, 0, 1, 1])
        self.assertPixel(out[0][1], [.5, 0, .5, 1])

    def test_soft_edge_composites_over_light_and_dark_plates(self):
        # A green-contaminated red edge lands inside the transition band.
        source = [[[.5, .5, 0, .6]]]
        edge_effect = deepcopy(self.effect)
        edge_effect['operation']['parameters']['tolerance'] = .3
        matte, foreground = self.key(source, effect=edge_effect)
        self.assertGreater(matte[0][0], 0)
        self.assertLess(matte[0][0], 1)
        # Spill suppression reduces the green edge contribution before alpha-over.
        no_spill = deepcopy(edge_effect)
        no_spill['operation']['parameters']['spill'] = 0
        plain_matte, plain_foreground = self.key(source, effect=no_spill)
        for plate in ([1, 1, 1, 1], [0, 0, 0, 1]):
            result = self.composite(foreground, matte, [[plate]])[0][0]
            plain = self.composite(plain_foreground, plain_matte, [[plate]])[0][0]
            self.assertLess(result[1], plain[1])
            self.assertTrue(all(0 <= c <= 1 for c in result[:3]))

    def test_unrelated_hdr_color_is_preserved(self):
        source = [[[4, -2, 3, 1]]]
        matte, foreground = self.key(source)
        self.assertEqual(matte, [[1]])
        self.assertEqual(foreground, source)

    def test_disabled_key_is_identity_with_full_coverage(self):
        effect = deepcopy(self.effect)
        effect['enabled'] = False
        source = [[[0, 1, 0, .25], [4, -1, 3, 1]]]
        matte, foreground = self.key(source, effect=effect)
        self.assertEqual(matte, [[1, 1]])
        self.assertEqual(foreground, source)

    def test_equivalent_straight_and_premultiplied_inputs(self):
        straight = [[[.5, .5, 0, .6]]]
        premultiplied = [[[.3, .3, 0, .6]]]
        sm, sf = self.key(straight)
        pm, pf = self.key(premultiplied, alpha='premultiplied')
        self.assertEqual(sm, pm)
        self.assertPixel(sf[0][0], pf[0][0])
        plate = [[[.2, .4, .8, 1]]]
        self.assertPixel(self.composite(sf, sm, plate)[0][0],
                         self.composite(pf, pm, plate)[0][0])

    def test_rejects_malformed_frames_key_colors_and_conventions(self):
        valid = [[[0, 1, 0, 1]]]
        bad_frames = [[], [[ [0, 1, 0] ]], [[[0, 1, 0, 1]], []],
                      [[[0, 1, 0, 1.1]]], [[[float('nan'), 0, 0, 1]]],
                      [[[0, 0, 0, 0]] * 1, []]]
        for frame in bad_frames:
            with self.subTest(frame=frame), self.assertRaises(RigError):
                self.key(frame)
        for color in (None, [0, 1], [0, 1, 0, 1], [0, True, 0],
                      [float('inf'), 0, 0]):
            with self.subTest(color=color), self.assertRaises(RigError):
                self.key(valid, color)
        with self.assertRaises(RigError):
            self.key(valid, alpha='unknown')
        effect = deepcopy(self.effect)
        effect['operation']['parameters']['tolerance'] = 2
        with self.assertRaises(RigError):
            self.key(valid, effect=effect)


if __name__ == '__main__':
    unittest.main()
