"""Three-layer scene-linear alpha workflow checks against a premultiplied oracle."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite
from cinematics3d_contracts import default_effect


TOLERANCE = 1e-12


def effect_with_opacity(opacity):
    effect = default_effect('alpha-composite', 'over')
    effect['operation']['parameters']['opacity'] = opacity
    return effect


def to_premultiplied(image):
    return [[[*[channel * pixel[3] for channel in pixel[:3]], pixel[3]]
             for pixel in row] for row in image]


def to_straight(image):
    result = []
    for row in image:
        converted = []
        for pixel in row:
            alpha = pixel[3]
            rgb = [channel / alpha for channel in pixel[:3]] if alpha else [0.0, 0.0, 0.0]
            converted.append([*rgb, alpha])
        result.append(converted)
    return result


def over_oracle(foreground, background, matte, opacity):
    """Return straight and premultiplied results using explicit premul math."""
    straight_rows, premul_rows = [], []
    for fg_row, bg_row, mask_row in zip(foreground, background, matte):
        straight_row, premul_row = [], []
        for fg, bg, coverage in zip(fg_row, bg_row, mask_row):
            fa = fg[3] * coverage * opacity
            ba = bg[3]
            alpha = fa + ba * (1 - fa)
            premul_rgb = [fg[i] * fa + bg[i] * ba * (1 - fa) for i in range(3)]
            rgb = [channel / alpha for channel in premul_rgb] if alpha else [0.0, 0.0, 0.0]
            straight_row.append([*rgb, alpha])
            premul_row.append([*premul_rgb, alpha])
        straight_rows.append(straight_row)
        premul_rows.append(premul_row)
    return straight_rows, premul_rows


class LayeredAlphaWorkflowTests(unittest.TestCase):
    def assertImageClose(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(len(actual_row), len(expected_row))
            for actual_pixel, expected_pixel in zip(actual_row, expected_row):
                for actual_value, expected_value in zip(actual_pixel, expected_pixel):
                    self.assertAlmostEqual(actual_value, expected_value, delta=TOLERANCE)

    def test_three_layers_grouping_conventions_and_transparent_intermediate(self):
        bottom = [[
            [0.25, 3.0, -1.5, 0.35],
            [-2.0, 0.4, 5.0, 0.0],
            [1.5, -0.75, 0.2, 0.8],
        ]]
        middle = [[
            [4.0, -0.5, 2.0, 0.55],
            [900.0, -300.0, 80.0, 0.0],
            [-0.25, 2.5, 6.0, 0.25],
        ]]
        foreground = [[
            [-1.0, 4.5, 0.75, 0.7],
            [3.0, -2.0, 1.25, 0.45],
            [8.0, 0.5, -3.0, 0.9],
        ]]
        matte = [[0.3, 0.8, 0.55]]
        opacity = 0.65
        identity_matte = [[1.0, 1.0, 1.0]]
        identity_effect = effect_with_opacity(1.0)
        top_effect = effect_with_opacity(opacity)

        # Independent oracle: each intermediate is expressed in premultiplied RGB.
        middle_over_bottom = over_oracle(middle, bottom, identity_matte, 1.0)[1]
        expected_straight, expected_premul = over_oracle(
            foreground, to_straight(middle_over_bottom), matte, opacity)

        # Right grouping: middle over bottom, then foreground over that result.
        mid_bottom = composite(middle, bottom, identity_matte, identity_effect,
                               alpha='straight', output_alpha='premultiplied')
        top_over_right = composite(to_premultiplied(foreground), mid_bottom, matte,
                                   top_effect, alpha='premultiplied',
                                   output_alpha='premultiplied')
        self.assertImageClose(top_over_right, expected_premul)
        self.assertImageClose(to_straight(top_over_right), expected_straight)

        # Left grouping: foreground over middle, convert the intermediate, then bottom.
        top_mid = composite(foreground, middle, matte, top_effect,
                            alpha='straight', output_alpha='premultiplied')
        top_mid_straight = to_straight(top_mid)
        left_straight = composite(top_mid_straight, bottom, identity_matte,
                                  identity_effect, alpha='straight',
                                  output_alpha='straight')
        self.assertImageClose(left_straight, expected_straight)
        left_premul = composite(top_mid, to_premultiplied(bottom),
                                identity_matte, identity_effect,
                                alpha='premultiplied', output_alpha='premultiplied')
        self.assertImageClose(left_premul, expected_premul)

        # Isolate layer order by using the same full coverage and opacity in both calls.
        forward_order = composite(foreground, middle, identity_matte, identity_effect,
                                  alpha='straight', output_alpha='straight')
        reversed_order = composite(middle, foreground, identity_matte, identity_effect,
                                  alpha='straight', output_alpha='straight')
        self.assertImageClose(forward_order, over_oracle(
            foreground, middle, identity_matte, 1.0)[0])
        self.assertImageClose(reversed_order, over_oracle(
            middle, foreground, identity_matte, 1.0)[0])
        self.assertGreater(max(abs(a - b)
                               for a, b in zip(reversed_order[0][0][:3],
                                               forward_order[0][0][:3])),
                           0.1)
        self.assertEqual(mid_bottom[0][1], [0.0, 0.0, 0.0, 0.0])

    def test_composite_does_not_mutate_any_input(self):
        foreground = [[[2.5, -1.0, 3.0, 0.4]]]
        background = [[[-0.5, 4.0, 1.25, 0.75]]]
        matte = [[0.35]]
        effect = effect_with_opacity(0.6)
        originals = deepcopy((foreground, background, matte, effect))
        composite(foreground, background, matte, effect,
                  alpha='straight', output_alpha='premultiplied')
        self.assertEqual((foreground, background, matte, effect), originals)


if __name__ == '__main__':
    unittest.main()
