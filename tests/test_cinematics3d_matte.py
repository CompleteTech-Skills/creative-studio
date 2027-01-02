"""Coverage matte cleanup checks against small independent grid oracles."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite
from cinematics3d_contracts import default_effect
from cinematics3d_matte import clean_matte, MAX_PIXELS
from rig_errors import RigError


def neighborhood(mask, radius, operation):
    """Slow square-neighborhood oracle with replicated image boundaries."""
    height, width = len(mask), len(mask[0])
    result = []
    for y in range(height):
        row = []
        for x in range(width):
            values = [mask[min(height - 1, max(0, y + dy))]
                      [min(width - 1, max(0, x + dx))]
                      for dy in range(-radius, radius + 1)
                      for dx in range(-radius, radius + 1)]
            if operation == 'erode':
                row.append(min(values))
            elif operation == 'dilate':
                row.append(max(values))
            else:
                row.append(sum(values) / len(values))
        result.append(row)
    return result


class MatteTests(unittest.TestCase):
    def assertMaskClose(self, actual, expected):
        self.assertEqual((len(actual), len(actual[0])),
                         (len(expected), len(expected[0])))
        for actual_row, expected_row in zip(actual, expected):
            for actual_value, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual_value, expected_value, places=12)

    def test_hole_and_thin_line_against_independent_morphology_oracle(self):
        hole = [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
        self.assertMaskClose(clean_matte(hole, [{'type': 'dilate', 'radius': 1}]),
                             neighborhood(hole, 1, 'dilate'))
        thin_line = [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]
        self.assertMaskClose(clean_matte(thin_line, [{'type': 'erode', 'radius': 1}]),
                             neighborhood(thin_line, 1, 'erode'))

    def test_fractional_feather_and_constant_masks(self):
        edge = [[0.0, 0.25, 0.75, 1.0], [0.0, 0.25, 0.75, 1.0]]
        self.assertMaskClose(clean_matte(edge, [{'type': 'feather', 'radius': 1}]),
                             neighborhood(edge, 1, 'feather'))
        for value in (0.0, 0.375, 1.0):
            mask = [[value] * 3 for _ in range(2)]
            for operation in ('erode', 'dilate', 'feather'):
                result = clean_matte(mask, [{'type': operation, 'radius': 2}])
                self.assertMaskClose(result, mask)

    def test_border_subject_and_zero_radius_identity_are_new_masks(self):
        subject = [[1, 1, 0], [1, 1, 0], [0, 0, 0]]
        self.assertMaskClose(clean_matte(subject, [{'type': 'dilate', 'radius': 1}]),
                             neighborhood(subject, 1, 'dilate'))
        original = [[0.0, 0.25, 0.75], [1.0, 0.5, 0.0]]
        result = clean_matte(original, [{'type': 'feather', 'radius': 0}])
        self.assertEqual(result, original)
        self.assertIsNot(result, original)
        self.assertTrue(all(a is not b for a, b in zip(result, original)))

    def test_operations_are_ordered_and_holdout_uses_fractional_coverage(self):
        source = [[0.0, 0.25, 1.0]]
        held = clean_matte(source, [
            {'type': 'invert'}, {'type': 'holdout', 'mask': [[0.0, 0.5, 1.0]]},
        ])
        self.assertMaskClose(held, [[1.0, 0.375, 0.0]])
        first = clean_matte(source, [{'type': 'dilate', 'radius': 1}, {'type': 'invert'}])
        second = clean_matte(source, [{'type': 'invert'}, {'type': 'dilate', 'radius': 1}])
        self.assertNotEqual(first, second)

    def test_hdr_foreground_composites_over_contrasting_plate(self):
        matte = clean_matte([[0.0, 0.25, 0.75, 1.0]], [])
        foreground = [[[8.0, 2.0, 0.5, 1.0] for _ in matte[0]]]
        plate = [[[0.0, 0.0, 4.0, 1.0] for _ in matte[0]]]
        output = composite(foreground, plate, matte,
                           default_effect('alpha-composite', 'over'),
                           alpha='straight', output_alpha='straight')
        for actual, coverage in zip(output[0], matte[0]):
            self.assertAlmostEqual(actual[0], 8 * coverage)
            self.assertAlmostEqual(actual[1], 2 * coverage)
            self.assertAlmostEqual(actual[2], 0.5 * coverage + 4 * (1 - coverage))
            self.assertEqual(actual[3], 1)
        self.assertEqual(output[0][0], [0.0, 0.0, 4.0, 1.0])
        self.assertEqual(output[0][-1], [8.0, 2.0, 0.5, 1.0])

    def test_feathered_non_binary_edges_stay_in_unit_interval_for_composite_and_invert(self):
        cases = (
            [[0.9, 1.0, 1.0, 1.0, 1.0]],
            [[0.0, 41 / 255, 1.0, 1.0, 1.0, 1.0, 1.0]],
            [[0.9], [1.0], [1.0], [1.0], [1.0]],
        )
        effect = default_effect('alpha-composite', 'over')
        for mask in cases:
            with self.subTest(mask=mask):
                feathered = clean_matte(mask, [{'type': 'feather', 'radius': 1}])
                self.assertMaskClose(feathered, neighborhood(mask, 1, 'feather'))
                for row in feathered:
                    for value in row:
                        self.assertGreaterEqual(value, 0.0)
                        self.assertLessEqual(value, 1.0)
                inverted_chained = clean_matte(
                    mask, [{'type': 'feather', 'radius': 1}, {'type': 'invert'}])
                inverted_second = clean_matte(feathered, [{'type': 'invert'}])
                self.assertEqual(inverted_chained, inverted_second)
                for row in inverted_chained:
                    for value in row:
                        self.assertGreaterEqual(value, 0.0)
                        self.assertLessEqual(value, 1.0)
                foreground = [[[6.0, 1.5, 0.5, 1.0] for _ in row] for row in feathered]
                plate = [[[0.0, 0.25, 3.0, 1.0] for _ in row] for row in feathered]
                for matte in (feathered, inverted_chained):
                    output = composite(foreground, plate, matte, effect,
                                       alpha='straight', output_alpha='straight')
                    for out_row, mask_row in zip(output, matte):
                        for actual, coverage in zip(out_row, mask_row):
                            self.assertAlmostEqual(actual[0], 6.0 * coverage)
                            self.assertAlmostEqual(actual[1], 1.5 * coverage + 0.25 * (1.0 - coverage))
                            self.assertAlmostEqual(actual[2], 0.5 * coverage + 3.0 * (1.0 - coverage))
                            self.assertEqual(actual[3], 1.0)

    def test_rejects_bad_dimensions_coverage_operations_and_radii(self):
        good = [[0.0, 1.0], [0.5, 0.25]]
        bad_masks = [[], [[]], [[0.0, 1.0], [0.5]],
                     [[-0.1]], [[1.1]], [[float('nan')]], [[float('inf')]], [[True]]]
        for mask in bad_masks:
            with self.subTest(mask=repr(mask)), self.assertRaises(RigError):
                clean_matte(mask, [])
        bad_ops = [[{'type': 'unknown'}], [{'type': 'erode'}],
                   [{'type': 'dilate', 'radius': -1}],
                   [{'type': 'feather', 'radius': 0.5}],
                   [{'type': 'dilate', 'radius': 4097}],
                   [{'type': 'invert', 'radius': 1}],
                   [{'type': 'invert', 'unexpected': 1}],
                   [{'type': 'holdout', 'mask': [[1.0]]}]]
        for operations in bad_ops:
            with self.subTest(operations=operations), self.assertRaises(RigError):
                clean_matte(good, operations)

    def test_preflights_image_dimensions_and_budget(self):
        with self.assertRaises(RigError):
            clean_matte([[0.0, 0.0], [0.0]], [])
        with self.assertRaises(RigError):
            clean_matte([[0.0] * 3 for _ in range(2)], [], max_pixels=5)
        self.assertEqual(MAX_PIXELS, 1_000_000)

    def test_large_radius_is_bounded_and_does_not_expand_pixel_work(self):
        mask = [[0.0, 1.0, 0.0]]
        self.assertMaskClose(clean_matte(mask, [{'type': 'dilate', 'radius': 4096}]),
                             [[1.0, 1.0, 1.0]])


if __name__ == '__main__':
    unittest.main()
