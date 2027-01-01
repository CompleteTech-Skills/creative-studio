"""Analytic checks for scene-linear area-light shadow edge measurements."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_shadow_metrics import measure_shadow_sweep


def ramp_image(width, height, *, axis='x', start=8.0, span=8.0, exposure=1.0,
               interrupted=False):
    """Return reference and shadowed scalar images with a known 10–90% ramp."""
    reference = [[0.8 * exposure for _ in range(width)] for _ in range(height)]
    shadowed = []
    for y in range(height):
        row = []
        for x in range(width):
            coordinate = x if axis == 'x' else y
            transmission = max(0.0, min(1.0, (coordinate - start) / span))
            if interrupted and start + span * .45 < coordinate < start + span * .55:
                transmission = 0.0
            row.append(.8 * exposure * transmission)
        shadowed.append(row)
    return reference, shadowed


class ShadowSweepTests(unittest.TestCase):
    def test_analytic_ramps_measure_ten_to_ninety_width_in_both_orientations(self):
        for axis, line in (('x', ((0, 8), (31, 8))), ('y', ((8, 0), (8, 31)))):
            for span in (5.0, 12.0):
                reference, shadowed = ramp_image(32, 32, axis=axis, span=span)
                with self.subTest(axis=axis, span=span):
                    result = measure_shadow_sweep(reference, shadowed, [line])
                    self.assertEqual(result['status'], 'measured')
                    self.assertAlmostEqual(result['width_px'], .8 * span, places=6)
                    self.assertEqual(len(result['lines']), 1)
                    self.assertIsNone(result['lines'][0]['exclusion'])

    def test_parallel_lines_report_sample_spread_and_exposure_cancels(self):
        reference, shadowed = ramp_image(32, 20, span=10, exposure=3.5)
        result = measure_shadow_sweep(reference, shadowed,
                                      [((0, 4), (31, 4)), ((0, 15), (31, 15))])
        self.assertEqual(result['status'], 'measured')
        self.assertAlmostEqual(result['width_px'], 8.0, places=6)
        self.assertAlmostEqual(result['spread_px'], 0.0, places=6)

    def test_hard_edge_has_zero_transition_width(self):
        reference = [[1.0] * 24 for _ in range(8)]
        shadowed = [[0.0 if x < 12 else 1.0 for x in range(24)] for _ in range(8)]
        result = measure_shadow_sweep(reference, shadowed, [((0, 4), (23, 4))])
        self.assertEqual(result['status'], 'measured')
        self.assertAlmostEqual(result['width_px'], 0.0, places=6)

    def test_dark_reference_region_is_excluded(self):
        reference, shadowed = ramp_image(32, 12)
        for y in range(12):
            for x in range(32):
                reference[y][x] = shadowed[y][x] = 0.0
        result = measure_shadow_sweep(reference, shadowed, [((0, 6), (31, 6))])
        self.assertEqual(result['status'], 'unmeasurable')
        self.assertIsNotNone(result['lines'][0]['exclusion'])

    def test_interrupted_profile_is_unmeasurable(self):
        reference, shadowed = ramp_image(32, 12, span=12, interrupted=True)
        result = measure_shadow_sweep(reference, shadowed, [((0, 6), (31, 6))])
        self.assertEqual(result['status'], 'unmeasurable')
        self.assertIsNotNone(result['lines'][0]['exclusion'])

    def test_multiple_edges_and_incomplete_transition_are_unmeasurable(self):
        reference = [[1.0] * 32 for _ in range(8)]
        multiple = [[0.0 if 6 <= x < 10 or 20 <= x < 24 else 1.0
                     for x in range(32)] for _ in range(8)]
        incomplete = [[0.5] * 32 for _ in range(8)]
        for pixels in (multiple, incomplete):
            result = measure_shadow_sweep(reference, pixels, [((0, 4), (31, 4))])
            self.assertEqual(result['status'], 'unmeasurable')
            self.assertIsNotNone(result['lines'][0]['exclusion'])

    def test_rejects_mismatched_dimensions_nonlinear_and_nonfinite_input(self):
        reference, shadowed = ramp_image(16, 8)
        with self.assertRaises(ValueError):
            measure_shadow_sweep(reference, shadowed[:-1], [((0, 4), (15, 4))])
        with self.assertRaises(ValueError):
            measure_shadow_sweep(reference, shadowed, [((0, 4), (15, 4))], encoding='srgb')
        bad = [row[:] for row in shadowed]
        bad[2][3] = float('nan')
        with self.assertRaises(ValueError):
            measure_shadow_sweep(reference, bad, [((0, 4), (15, 4))])

    def test_bounds_work_for_image_and_lines(self):
        reference, shadowed = ramp_image(16, 8)
        with self.assertRaises(ValueError):
            measure_shadow_sweep(reference, shadowed, [((0, 4), (15, 4))], max_samples=4)


if __name__ == '__main__':
    unittest.main()
