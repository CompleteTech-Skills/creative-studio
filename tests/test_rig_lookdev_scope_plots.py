"""Deterministic RGB waveform and Rec.709 CbCr scope plots."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'numpy is optional in the delivery environment')
class ScopePlotTests(unittest.TestCase):
    def test_waveform_tracks_columns_and_rgb_channels(self):
        from lookdev_scopes import rgb_waveform

        # Values are sRGB code values. The parade stacks R, G and B into
        # thirds of the plot while retaining source columns on the x axis.
        samples = np.array([[[0.0, 0.25, 1.0], [1.0, 0.5, 0.0]]])
        plot, stats = rgb_waveform(samples, encoding='srgb')
        self.assertEqual(plot.shape, (256, 256, 3))
        self.assertEqual(plot.dtype, np.uint8)
        self.assertGreater(plot[85, 0, 0], 0)
        self.assertGreater(plot[149, 0, 1], 0)
        self.assertGreater(plot[170, 0, 2], 0)
        self.assertGreater(plot[0, 255, 0], 0)
        self.assertGreater(plot[128, 255, 1], 0)
        self.assertGreater(plot[255, 255, 2], 0)
        self.assertEqual(stats['underexposed_pct'], 0.0)
        self.assertEqual(stats['clipped_pct'], 100.0)
        self.assertEqual(stats['gamut_violation_pct'], 0.0)

    def test_single_column_ramp_uses_the_centered_source_column(self):
        from lookdev_scopes import rgb_waveform

        ramp = np.linspace(0.0, 1.0, 5)
        samples = np.repeat(ramp[:, None, None], 3, axis=2)
        plot, _ = rgb_waveform(samples, encoding='srgb')
        self.assertTrue(np.all(plot[:, 128, :] >= 0))
        self.assertGreater(plot[0, 128, 0], 0)
        self.assertGreater(plot[255, 128, 2], 0)
        for channel in range(3):
            expected_rows = np.rint((channel + 1 - ramp) * 255 / 3).astype(int)
            for row in expected_rows:
                self.assertGreater(plot[row, 128, channel], 0)

    def test_vectorscope_neutral_and_rec709_primary_coordinates(self):
        from lookdev_scopes import vectorscope

        # Cb=(B-Y)/1.8556, Cr=(R-Y)/1.5748, with Rec.709 luma.
        colors = np.array([[[.18, .18, .18], [1., 0., 0.],
                            [0., 1., 0.], [0., 0., 1.]]])
        plot, stats = vectorscope(colors, encoding='linear')
        self.assertEqual(plot.shape, (256, 256, 3))
        self.assertEqual(plot.dtype, np.uint8)
        self.assertGreater(np.max(plot[127:129, 127:129]), 0)  # neutral center

        # The input is scene-linear, so first encode the signal using the
        # documented sRGB transfer before computing encoded-domain CbCr.
        signal = np.where(colors[0] <= .0031308, 12.92 * colors[0],
                          1.055 * colors[0] ** (1 / 2.4) - .055)
        y = np.array([.2126, .7152, .0722])
        cb = (signal[:, 2] - signal @ y) / 1.8556
        cr = (signal[:, 0] - signal @ y) / 1.5748
        x = np.rint((cb + .5) * 255).astype(int)
        row = np.rint((.5 - cr) * 255).astype(int)
        for px, py in zip(x[1:], row[1:]):
            region = plot[max(0, py - 1):py + 2, max(0, px - 1):px + 2]
            self.assertTrue(np.any(region > 0), (px, py))
        self.assertEqual(stats['underexposed_pct'], 0.0)
        self.assertEqual(stats['clipped_pct'], 75.0)
        self.assertEqual(stats['gamut_violation_pct'], 0.0)
        targets = stats['rec709_color_targets']
        for level in ('75%', '100%'):
            percent = int(level[:-1])
            for name in ('white', 'red', 'green', 'blue'):
                self.assertIn(name, targets[level])
                rgb = np.full(3, percent / 100.0) if name == 'white' else np.zeros(3)
                if name != 'white':
                    rgb[{'red': 0, 'green': 1, 'blue': 2}[name]] = percent / 100.0
                target_y = float(rgb @ y)
                target_cb = (rgb[2] - target_y) / 1.8556
                target_cr = (rgb[0] - target_y) / 1.5748
                expected = (int(np.rint((target_cb + .5) * 255)),
                            int(np.rint((.5 - target_cr) * 255)))
                self.assertEqual(list(targets[level][name]), list(expected))

    def test_hdr_diagnostics_precede_display_clamping_and_repeat(self):
        from lookdev_scopes import rgb_waveform, vectorscope

        samples = np.array([[[0., 0., 0.], [.18, .18, .18],
                             [1., 1., 1.], [2., .5, .25]]])
        for scope in (rgb_waveform, vectorscope):
            first, stats = scope(samples, encoding='linear')
            again, again_stats = scope(samples.copy(), encoding='linear')
            np.testing.assert_array_equal(first, again)
            self.assertEqual(stats, again_stats)
            self.assertEqual(stats['underexposed_pct'], 25.0)
            self.assertEqual(stats['clipped_pct'], 50.0)
            self.assertEqual(stats['gamut_violation_pct'], 25.0)
            self.assertEqual((stats['underexposed_count'], stats['underexposed_denominator']), (1, 4))
            self.assertEqual((stats['clipped_count'], stats['clipped_denominator']), (2, 4))
            self.assertEqual((stats['gamut_violation_count'], stats['gamut_violation_denominator']), (1, 4))
            self.assertTrue(np.isfinite(first).all())

    def test_invalid_nonfinite_and_oversized_inputs_are_rejected(self):
        from lookdev_scopes import MAX_PIXELS, rgb_waveform, vectorscope

        invalid = [np.array([[[np.nan, 0., 0.]]]),
                   np.array([[[0., np.inf, 0.]]]),
                   np.zeros((0, 1, 3)),
                   np.zeros((1, MAX_PIXELS + 1, 3))]
        for scope in (rgb_waveform, vectorscope):
            for samples in invalid:
                with self.subTest(scope=scope.__name__, shape=samples.shape):
                    with self.assertRaises(ValueError):
                        scope(samples, encoding='linear')

