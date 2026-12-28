"""Offline linear-frame bloom and glow behavior."""
import math
import sys
import unittest
from fractions import Fraction
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from rig_errors import RigError
from cinematics3d_bloom import apply_effect


def effect(kind, **params):
    doc = default_effect(kind, kind)
    doc['operation']['parameters'].update(params)
    return doc


def frame(size=15):
    result = np.zeros((size, size, 4), dtype=np.float64)
    result[..., 3] = 1
    return result


class BloomTests(unittest.TestCase):
    def test_premultiplied_cutoff_independent_of_distant_sign(self):
        doc = effect('glow', threshold=.3, radius_pixels=1)
        for vertical in (False, True):
            image = frame(5)[:1].copy()
            image[0, 0] = [-2**55, .09, 0, .3]
            if vertical:
                image = image.transpose(1, 0, 2).copy()
            distant = image.copy()
            distant[..., 0].flat[-1] = 1
            first = apply_effect(image, doc, alpha='premultiplied')
            second = apply_effect(distant, doc, alpha='premultiplied')
            self.assertLess(first[..., 0].flat[1], 0)
            self.assertEqual(first[..., 0].flat[1], second[..., 0].flat[1])

        # A distant negative channel selects exact summation. Both paths must
        # preserve the same excess, including in channels below the peak.
        for operation, area in ((doc, 9), (effect('bloom', threshold=.3, strength=1), 81)):
            for peak in (.09, .09000000000000002, .09 + 1024 * math.ulp(.09)):
                excess = Fraction(peak) - Fraction(.3) ** 2
                expected = [float(excess / area), float(excess / (2 * area))]
                image = frame(7)[:1].copy()
                image[0, 0] = [peak, peak / 2, 0, .3]
                for distant in (0, -1):
                    image[0, -1, :2] = distant
                    for source in (image, image.transpose(1, 0, 2)):
                        with self.subTest(area=area, peak=peak, distant=distant, shape=source.shape):
                            result = apply_effect(source, operation, alpha='premultiplied')
                            np.testing.assert_array_equal(result.reshape(-1, 4)[1, :2], expected)

    def test_premultiplied_cutoff_rounding_to_zero(self):
        tiny = math.ulp(0.)
        doc = effect('glow', threshold=tiny, radius_pixels=1)
        image = frame(5)[:1]
        image[0, 0] = [5 * tiny, 0, 0, .5]
        expected = float((Fraction(5 * tiny) - Fraction(tiny) / 2) / 9)
        for distant in (0, -1):
            with self.subTest(distant=distant):
                image[0, -1, 0] = distant
                result = apply_effect(image, doc, alpha='premultiplied')
                self.assertEqual(result[0, 1, 0], expected)

    def test_subnormal_excess_survives_bloom_gain(self):
        cutoff = 2.0**-1019
        image = frame(2)[:1]
        for alpha, threshold, coverage in (('straight', cutoff, 1), ('premultiplied', 1, cutoff)):
            doc = effect('bloom', threshold=threshold, strength=10)
            for steps in (1, 2):
                with self.subTest(alpha=alpha, steps=steps):
                    peak = cutoff + steps * math.ulp(cutoff)
                    image[0, 0] = [peak, 0, 0, coverage]
                    expected = float((Fraction(peak) - Fraction(cutoff)) * 10 / 81)
                    result = apply_effect(image, doc, alpha=alpha)
                    self.assertEqual(result[0, 1, 0], expected)

    def test_weak_channel_survives_bloom_averaging_and_gain(self):
        doc = effect('bloom', threshold=0, strength=10)
        image = frame(7)[:1]
        for red in (10 * math.ulp(0.), np.finfo(np.float64).tiny):
            image[0, 0, :3] = [red, 1, 0]
            expected = float(Fraction(red) * 10 / 81)
            for alpha in ('straight', 'premultiplied'):
                for source in (image, image.transpose(1, 0, 2)):
                    for distant in (0, -1):
                        with self.subTest(red=red, alpha=alpha, shape=source.shape, distant=distant):
                            source[..., 0].flat[-1] = distant
                            result = apply_effect(source, doc, alpha=alpha)
                            self.assertEqual(result[..., 0].flat[1], expected)

    def test_weak_channels_accumulate_before_source_rounding(self):
        tiny = math.ulp(0.)
        # Each covered red sample rounds to zero before filtering, but nine
        # together produce a representable halo after amplification.
        image = frame(4)
        image[:3, :3] = [tiny, 1, 0, .5]
        bloom = effect('bloom', threshold=0, strength=10)
        result = apply_effect(image, bloom, alpha='straight')
        self.assertEqual(result[3, 3, 0], tiny)

    def test_weak_channel_accumulates_before_threshold_rounding(self):
        tiny = math.ulp(0.)
        # Thresholding leaves four samples of 1.25 units. Rounding them to
        # one unit each would lose the glow at the center (5/9 versus 4/9).
        image = frame(3)
        image[:, 0, :3] = [5 * tiny, 1, 0]
        image[1, 2] = image[1, 0]
        glow = effect('glow', threshold=.75, radius_pixels=1)
        result = apply_effect(image, glow, alpha='premultiplied')
        self.assertEqual(result[1, 1, 0], tiny)

    def test_premultiplied_gain_preserves_subnormal_factors(self):
        tiny = math.ulp(0.)
        image = frame(7)[:1]
        # Both strength * coverage and filtered light * strength can lose
        # precision before the third factor is applied.
        for light, strength, coverage in ((2.**900, 1.5, tiny), (1.375, tiny, .375)):
            image[0, 0, 0] = 81 * light
            image[0, 1, 3] = coverage
            doc = effect('bloom', threshold=0, strength=strength)
            expected = float(Fraction(light) * Fraction(strength) * Fraction(coverage))
            for distant in (0, -1):
                with self.subTest(strength=strength, distant=distant):
                    image[0, -1, 0] = distant
                    result = apply_effect(image, doc, alpha='premultiplied')
                    self.assertEqual(result[0, 1, 0], expected)

    def test_subnormal_glow_independent_of_distant_sign(self):
        tiny = math.ulp(0.)
        glow = effect('glow', threshold=0, radius_pixels=1)
        image = frame(5)[:1]
        image[0, 1, 3] = tiny
        image[0, 2, 0] = 1e-20
        # The weak source puts the halo just above 0.5 or 2.5 subnormal
        # units. Rounding the blur first would produce 0 or 2 units.
        for red, expected in ((4.5, tiny), (22.5, 3 * tiny)):
            image[0, 0, 0] = red
            for distant in (0, -1):
                with self.subTest(red=red, distant=distant):
                    image[0, -1, 0] = distant
                    result = apply_effect(image, glow, alpha='premultiplied')
                    self.assertEqual(result[0, 1, 0], expected)

    def test_subnormal_bloom_rounds_after_strength_and_coverage(self):
        tiny = math.ulp(0.)
        bloom = effect('bloom', threshold=0, strength=tiny)
        # Each main source alone gives half a subnormal unit at pixel 1.
        # The second source tips the tie, even though the blur loses it.
        cases = [
            (bloom, 'straight', 40.5, 1e-20, 1),
            (bloom, 'premultiplied', 40.5, 1e-20, 1),
        ]
        for strength in (.5, 2):
            doc = effect('bloom', threshold=0, strength=strength)
            cases.append((doc, 'premultiplied', 81 * 2.**-500 / strength, 2.**-600, 2.**-575))
        for doc, alpha, main, residual, coverage in cases:
            image = frame(7)[:1]
            image[0, 0, 0] = main
            image[0, 1, 3] = coverage
            image[0, 2, 0] = residual
            for distant in (0, -1):
                with self.subTest(alpha=alpha, main=main, distant=distant):
                    image[0, -1, 0] = distant
                    result = apply_effect(image, doc, alpha=alpha)
                    self.assertEqual(result[0, 1, 0], tiny)

    def test_signed_halo_combines_with_destination_before_rounding(self):
        doc = effect('glow', threshold=0, radius_pixels=1)
        image = frame(3)[:1].copy()
        image[0, :, 0] = [9 * 2**55, -2**55, 9]
        for source in (image, image.transpose(1, 0, 2)):
            for alpha in ('straight', 'premultiplied'):
                with self.subTest(shape=source.shape, alpha=alpha):
                    result = apply_effect(source, doc, alpha=alpha)
                    self.assertEqual(result[..., 0].flat[1], 1)

    def test_impulse_bloom_symmetric_hdr_and_alpha(self):
        image = frame()
        image[7, 7, :3] = 10
        original = image.copy()
        result = apply_effect(image, effect('bloom', threshold=1, strength=1), alpha='straight')
        self.assertGreater(result[7, 7, 0], 10)
        self.assertGreater(result[7, 8, 0], 0)
        self.assertAlmostEqual(result[7, 8, 0], result[7, 6, 0])
        self.assertAlmostEqual(result[8, 7, 0], result[6, 7, 0])
        np.testing.assert_array_equal(result[..., 3], image[..., 3])
        np.testing.assert_array_equal(image, original)

    def test_threshold_edges_and_radius(self):
        image = frame()
        image[0, 0, :3] = 4
        image[8, 8, :3] = .5
        narrow = apply_effect(image, effect('glow', threshold=1, radius_pixels=1), alpha='straight')
        wide = apply_effect(image, effect('glow', threshold=1, radius_pixels=3), alpha='straight')
        self.assertEqual(narrow[-1, -1, 0], 0)
        self.assertEqual(narrow[8, 8, 0], .5)
        self.assertEqual(narrow[0, 2, 0], 0)
        self.assertGreater(wide[0, 2, 0], 0)

    def test_disabled_zero_strength_and_validation(self):
        image = frame()
        image[7, 7, 0] = 5
        disabled = effect('glow')
        disabled['enabled'] = False
        for doc in (disabled, effect('bloom', strength=0)):
            np.testing.assert_array_equal(apply_effect(image, doc, alpha='straight'), image)
        with self.assertRaises(RigError):
            apply_effect(image, effect('bloom', strength=-1), alpha='straight')
        with self.assertRaises(ValueError):
            apply_effect(image, effect('glare'), alpha='straight')
        for bad in (np.zeros((2, 2, 3)), np.zeros((0, 2, 4)), np.zeros((2, 2, 4), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                apply_effect(bad, effect('glow'), alpha='straight')
        with patch('cinematics3d_bloom.np.pad', side_effect=AssertionError('allocated filter')):
            large = np.zeros((1000, 1000, 4))
            disabled = effect('glow', radius_pixels=4096)
            disabled['enabled'] = False
            result = apply_effect(large, disabled, alpha='straight')
            np.testing.assert_array_equal(result, large)
            self.assertFalse(np.shares_memory(result, large))
            with self.assertRaises(ValueError):
                apply_effect(large, effect('glow', radius_pixels=4096), alpha='straight')
            large[0, 0, 3] = 2
            with self.assertRaises(ValueError):
                apply_effect(large, disabled, alpha='straight')

    def test_distant_hdr_does_not_erase_local_halo(self):
        doc = effect('glow', threshold=0, radius_pixels=1)
        for vertical in (False, True):
            for reverse in (False, True):
                image = np.zeros((1, 5, 4))
                image[..., 3] = 1
                image[0, :, 0] = [2**55, 0, 0, 3, 0]
                if reverse:
                    image = image[:, ::-1].copy()
                if vertical:
                    image = image.transpose(1, 0, 2).copy()
                result = apply_effect(image, doc, alpha='straight')
                edge = 0 if reverse else -1
                actual = result[edge, 0, 0] if vertical else result[0, edge, 0]
                self.assertAlmostEqual(actual, 3 / 9)

    def test_tiny_strength_and_coverage_preserve_hdr_halo(self):
        tiny = 2.0**-600
        image = np.zeros((1, 2, 4))
        image[0, 0] = [2.0**1000, 0, 0, 1]
        image[0, 1, 3] = tiny
        doc = effect('bloom', threshold=0, strength=tiny)
        for alpha, coverage in (('straight', 1), ('premultiplied', tiny)):
            with self.subTest(alpha=alpha):
                result = apply_effect(image, doc, alpha=alpha)
                np.testing.assert_allclose(result[0, 1, 0], 2.0**400 / 81 * coverage,
                                           rtol=1e-14, atol=0)

    def test_signed_hdr_cancellation_preserves_small_halo(self):
        doc = effect('glow', threshold=0, radius_pixels=1)
        for split_rows in (False, True):
            image = frame(3)
            image[0, 0, :2] = [2**55, 1]
            image[0, 1, :2] = [3, 1]
            image[int(split_rows), 2, :2] = [-2**55, 1]
            for vertical in (False, True):
                with self.subTest(split_rows=split_rows, vertical=vertical):
                    source = image.transpose(1, 0, 2) if vertical else image
                    result = apply_effect(source, doc, alpha='straight')
                    self.assertAlmostEqual(result[1, 1, 0], 3 / 9)

    def test_signed_hdr_threshold_survives_cancellation(self):
        image = frame(3)[:1]
        image[0, 0, :2] = [2**55, 0]
        image[0, 2, :2] = [-2**55, 2**54]
        for doc, area in ((effect('glow', threshold=1, radius_pixels=1), 9),
                          (effect('bloom', threshold=1, strength=1), 81)):
            for coverage in (1, .375):
                image[0, ::2, 3] = coverage
                for alpha in ('straight', 'premultiplied'):
                    source = image.copy()
                    if alpha == 'premultiplied':
                        source[..., :3] *= source[..., 3:4]
                    for pixels in (source, source.transpose(1, 0, 2)):
                        with self.subTest(area=area, coverage=coverage, alpha=alpha, shape=pixels.shape):
                            result = apply_effect(pixels, doc, alpha=alpha)
                            # Opposite red sources cancel, leaving corrections of -1 and +2.
                            self.assertEqual(result[..., 0].flat[1], coverage / area)

    def test_signed_hdr_near_threshold(self):
        image = frame(3)[:1]
        image[0, 0, 0] = 2
        image[0, 2, :2] = [-2**52, np.nextafter(1., 2.)]
        doc = effect('glow', threshold=1, radius_pixels=1)
        result = apply_effect(image, doc, alpha='straight')
        # The negative source extracts -2**52 / (2**52 + 1).
        self.assertEqual(result[0, 1, 0], 1 / (9 * (2**52 + 1)))

    def test_signed_windows_at_edges(self):
        image = frame(5)[:, :4]
        image[..., 1] = 1
        image[2, :, 0] = [2.0**900, 3, -2.0**900, 6]
        doc = effect('glow', threshold=0, radius_pixels=1)
        for source in (image, image.transpose(1, 0, 2)):
            red = source[..., 0]
            padded = np.pad(red, 1)
            result = apply_effect(source, doc, alpha='straight')
            for y, x in np.ndindex(red.shape):
                halo = math.fsum(padded[y:y + 3, x:x + 3].flat) / 9
                self.assertEqual(result[y, x, 0], red[y, x] + halo)

    def test_hdr_window_average_stays_finite(self):
        doc = effect('glow', threshold=0, radius_pixels=1)
        # Three columns also force a large intermediate into the vertical pass.
        for shape in ((1, 2), (2, 1), (2, 3)):
            with self.subTest(shape=shape), np.errstate(over='raise'):
                image = np.zeros((*shape, 4))
                image[..., 3] = 1
                image[..., :2] = [1e308, -1e308]
                counts = np.full(shape, 2)
                if shape == (2, 3):
                    counts[:] = [4, 6, 4]
                expected = image.copy()
                expected[..., :2] += counts[..., None] * (image[..., :2] / 9)
                result = apply_effect(image, doc, alpha='straight')
                np.testing.assert_allclose(result, expected, rtol=1e-14)

    def test_premultiplied_hdr_avoids_intermediate_overflow(self):
        image = frame(9)
        image[..., 0] = 1e308
        image[..., 3] = .01
        doc = effect('bloom', threshold=0, strength=10)
        with np.errstate(over='raise'):
            result = apply_effect(image, doc, alpha='premultiplied')
        np.testing.assert_allclose(result[4, 4], [1.1e308, 0, 0, .01], rtol=1e-14)

    def test_hdr_bloom_cancels_before_overflow(self):
        image = frame(9)
        image[[0, -1], :, 0] = 5e307
        image[:, [0, -1], 0] = 5e307
        image[4, 4, 0] = -1e308
        doc = effect('bloom', threshold=0, strength=10)
        # Only the center sees all 32 perimeter samples. Compute in units of 1e308.
        for alpha, coverage in (('straight', 1), ('premultiplied', .95)):
            with self.subTest(alpha=alpha), np.errstate(over='raise'):
                image[4, 4, 3] = coverage
                result = apply_effect(image, doc, alpha=alpha)
                expected = (32 * .5 / 81 * 10 * coverage - 1) * 1e308
                np.testing.assert_allclose(result[4, 4], [expected, 0, 0, coverage], rtol=1e-14)
                self.assertTrue(np.isfinite(result).all())

    def test_glow_residual_at_subnormal_midpoint(self):
        tiny = math.ulp(0.)
        image = frame(12)[:, :11]
        # (2/3 + 4/3 + 23/2) / 9 = 1.5 subnormal units, rounding to even.
        # Repeat ties across overlapping windows and after gaps on both axes.
        for row, sign in ((0, 1), (2, -1), (8, 1)):
            triple = [[tiny, 3], [2 * tiny, 3], [23 * tiny, 2]]
            image[row, :6, :2] = triple * 2
            image[row, 8:, :2] = triple
            image[row, :, 0] *= sign
        doc = effect('glow', threshold=1, radius_pixels=1)
        light = np.zeros(image.shape[:2], dtype=object)
        for y, x in np.ndindex(light.shape):
            red, peak = image[y, x, :2]
            if peak:
                light[y, x] = Fraction(red) * (1 - 1 / Fraction(peak))
        padded = np.pad(light, 1)
        for alpha in ('straight', 'premultiplied'):
            with self.subTest(alpha=alpha):
                result = apply_effect(image, doc, alpha=alpha)
                for y, x in np.ndindex(light.shape):
                    halo = sum(padded[y:y + 3, x:x + 3].flat, Fraction()) / 9
                    expected = float(Fraction(image[y, x, 0]) + halo)
                    self.assertEqual(result[y, x, 0], expected, (y, x))

    def test_hdr_residual_below_overflow_midpoint(self):
        limit = sys.float_info.max
        tiny = 2.0**-600
        image = frame(2)
        image[0, 0] = [limit, 0, 0, 2.0**-54]
        image[0, 1, 0] = 2.0**973
        image[1, 0, 0] = 2.0**917
        image[1, 1] = [-tiny, 1, 0, tiny]
        # The three positive samples put the first pixel exactly halfway
        # to overflow. Even the smallest negative correction breaks the tie.
        midpoint = Fraction(limit) + 2**970
        self.assertEqual(float(midpoint - Fraction(tiny)**2 / 9), limit)
        # Both windows cover the frame and have effective weight 1/9.
        for doc in (effect('glow', threshold=0, radius_pixels=1),
                    effect('bloom', threshold=0, strength=9)):
            with self.subTest(kind=doc['operation']['type']), np.errstate(over='raise'):
                result = apply_effect(image, doc, alpha='straight')
                self.assertEqual(result[0, 0, 0], limit)
                self.assertTrue(np.isfinite(result).all())

    def test_hdr_residual_at_overflow_midpoint(self):
        image = frame(3)[:2]
        image[0, 1] = [sys.float_info.max, 0, 0, 2.0**-54]
        image[0, 0, 0] = 2.0**973
        image[0, 2, 0] = 2.0**917
        # Thresholding removes 2 + 2**-54 from the top row. The bottom
        # row restores it exactly, but rounding 2/3 and 4/3 down hides overflow.
        image[1, :, :2] = [[1, 3], [2, 3], [2.0**-53, 2]]
        for doc in (effect('glow', threshold=1, radius_pixels=1),
                    effect('bloom', threshold=1, strength=9)):
            with self.subTest(kind=doc['operation']['type']), np.errstate(over='raise'):
                with self.assertRaisesRegex(ValueError, 'numeric range'):
                    apply_effect(image, doc, alpha='straight')

    def test_hdr_glow_roundoff_at_float64_limit(self):
        red = 9.98718408256842e307
        image = frame(5)[:4]
        image[..., 0] = red
        doc = effect('glow', threshold=0, radius_pixels=2)
        expected = float(Fraction(red) * 9 / 5)
        for alpha in ('straight', 'premultiplied'):
            with self.subTest(alpha=alpha), np.errstate(over='raise'):
                result = apply_effect(image, doc, alpha=alpha)
                self.assertEqual(result[2, 2, 0], expected)
                self.assertTrue(np.isfinite(result).all())

    def test_hdr_bloom_roundoff_at_float64_limit(self):
        # The center sees the full image in a 9 by 9 window. Rounding
        # before amplification can move the sum across the range boundary.
        image = frame(7)[:, :2]
        green = 1.1838466985678664e308
        image[..., 1] = green
        doc = effect('bloom', threshold=0, strength=3)
        expected = float(Fraction(green) * (1 + Fraction(14 * 3, 81)))
        with np.errstate(over='raise'):
            result = apply_effect(image, doc, alpha='straight')
        self.assertEqual(result[3, 0, 1], expected)

    def test_hdr_bloom_roundoff_masks_overflow(self):
        image = frame(4)[:, :3]
        blue = 8.226731295132632e307
        image[..., 2] = blue
        doc = effect('bloom', threshold=0, strength=8)
        with self.assertRaises(OverflowError):
            float(Fraction(blue) * (1 + Fraction(12 * 8, 81)))
        with np.errstate(over='raise'), self.assertRaisesRegex(ValueError, 'numeric range'):
            apply_effect(image, doc, alpha='premultiplied')

    def test_hdr_bloom_rejects_unrepresentable_sum(self):
        image = frame(9)
        image[..., 0] = 5e307
        doc = effect('bloom', threshold=0, strength=10)
        with np.errstate(over='raise'), self.assertRaisesRegex(ValueError, 'numeric range'):
            apply_effect(image, doc, alpha='straight')

    def test_rounded_filter_budget(self):
        doc = effect('glow', radius_pixels=2)
        image = np.zeros((2, 3, 4))
        # Rounded horizontal and vertical allocations need 20 and 30 samples.
        for shape in ((2, 3), (3, 2)):
            image = np.zeros((*shape, 4))
            with patch('cinematics3d_bloom.MAX_PADDED_SAMPLES', 29), patch(
                    'cinematics3d_bloom.np.pad', side_effect=AssertionError('allocated filter')):
                with self.assertRaisesRegex(ValueError, 'work budget'):
                    apply_effect(image, doc, alpha='straight')
            with patch('cinematics3d_bloom.MAX_PADDED_SAMPLES', 30):
                np.testing.assert_array_equal(apply_effect(image, doc, alpha='straight'), image)
        with patch('cinematics3d_bloom.np.pad', side_effect=AssertionError('allocated filter')):
            with self.assertRaisesRegex(ValueError, 'work budget'):
                apply_effect(np.zeros((900, 900, 4)), effect('glow', radius_pixels=3900), alpha='straight')

    @unittest.skipUnless(np.finfo(np.longdouble).max > np.finfo(np.float64).max,
                         'longdouble has no wider range than float64')
    def test_bypass_rejects_values_outside_float64_range(self):
        disabled = effect('glow')
        disabled['enabled'] = False
        for doc in (disabled, effect('bloom', strength=0)):
            for sign in (-1, 1):
                image = np.zeros((1, 1, 4), dtype=np.longdouble)
                image[0, 0, 0] = sign * (np.longdouble(np.finfo(np.float64).max) * 2)
                image[0, 0, 3] = 1
                with self.assertRaisesRegex(ValueError, 'numeric range'):
                    apply_effect(image, doc, alpha='straight')

    @unittest.skipUnless(np.finfo(np.longdouble).minexp < np.finfo(np.float64).minexp,
                         'longdouble has no wider exponent range than float64')
    def test_rejects_coverage_lost_to_float64_underflow(self):
        image = frame(2)[:1].astype(np.longdouble)
        # The covered source is 2**-52, even though its alpha rounds to zero.
        image[0, 0] = [2.0**1023, 0, 0, np.ldexp(np.longdouble(1), -1075)]
        glow = effect('glow', threshold=0, radius_pixels=1)
        disabled = effect('glow')
        disabled['enabled'] = False
        for doc, under in ((glow, 'ignore'), (disabled, 'raise'), (effect('bloom', strength=0), 'raise')):
            with self.subTest(enabled=doc['enabled'], under=under), np.errstate(under=under):
                with self.assertRaisesRegex(ValueError, 'float64'):
                    apply_effect(image, doc, alpha='straight')

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant,
                         'longdouble has no extra precision over float64')
    def test_rejects_rgb_rounded_to_threshold(self):
        image = frame(2)[:1].astype(np.longdouble)
        image[0, 0, 0] = np.nextafter(np.longdouble(1), np.longdouble(2))
        with self.assertRaisesRegex(ValueError, 'float64'):
            apply_effect(image, effect('bloom', threshold=1), alpha='premultiplied')

    def test_exact_longdouble_coverage_preserves_hdr_glow(self):
        image = frame(2)[:1].astype(np.longdouble)
        image[0, 0] = [2.0**1023, 0, 0, math.ulp(0.)]
        glow = effect('glow', threshold=0, radius_pixels=1)
        result = apply_effect(image, glow, alpha='straight')
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result[0, 0, 3], math.ulp(0.))
        self.assertEqual(result[0, 1, 0], 2.0**-51 / 9)

    def test_alpha_modes_and_hidden_colors(self):
        straight = frame(9)
        straight[4, 4] = [8, 4, 2, .5]
        straight[0, 0] = [100, 100, 100, 0]
        premul = straight.copy()
        premul[..., :3] *= premul[..., 3:4]
        doc = effect('glow', threshold=1, radius_pixels=2)
        a = apply_effect(straight, doc, alpha='straight')
        b = apply_effect(premul, doc, alpha='premultiplied')
        np.testing.assert_allclose(a[..., :3] * a[..., 3:4], b[..., :3])
        np.testing.assert_array_equal(a[..., 3], straight[..., 3])
        self.assertEqual(a[0, 1, 0], 0)


if __name__ == '__main__':
    unittest.main()
