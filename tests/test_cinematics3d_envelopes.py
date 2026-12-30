"""Exact-time sampling of caller-bound cinematic effect controls."""
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect, validate_document
from cinematics3d_envelopes import EffectEnvelope, apply_pixels
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
FPS = {'numerator': 24000, 'denominator': 1001}


def stamp(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1_000_000}


def shot():
    value = json.loads((ROOT / 'examples/cinematics3d/shot.json').read_text())
    value.update(id='shot-a', fps=FPS, start=stamp(9, 250_000), end=stamp(20))
    return value


def binding(effect, parameter, keys):
    return {'effect': {'kind': effect['kind'], 'id': effect['id'], 'version': effect['version']},
            'parameter': parameter, 'keys': keys}


class EffectEnvelopeTests(unittest.TestCase):
    def test_fractional_rate_offset_exact_keys_and_linear_sample(self):
        effect = default_effect('exposure', 'exposure-a')
        curve = binding(effect, 'stops', [
            {'time': stamp(10, 250_000), 'value': -2, 'interpolation': 'linear'},
            {'time': stamp(14, 250_000), 'value': 6, 'interpolation': 'linear'},
        ])
        envelope = EffectEnvelope(effect, shot(), [curve])
        exact = envelope.sample(stamp(10, 250_000))
        self.assertEqual(exact['effect']['operation']['parameters']['stops'], -2)
        middle = envelope.sample(stamp(12, 250_000))
        self.assertEqual(middle['effect']['operation']['parameters']['stops'], 2)
        self.assertEqual(middle['time'], F(12_250_000, 1_000_000))
        self.assertEqual(middle['source'], {'kind': effect['kind'], 'id': effect['id'], 'version': effect['version']})

    def test_step_exact_keys_and_detached_revalidated_effect(self):
        effect = default_effect('color-grade', 'grade-a')
        curve = binding(effect, 'saturation', [
            {'time': stamp(11), 'value': .5, 'interpolation': 'step'},
            {'time': stamp(13), 'value': 2, 'interpolation': 'step'},
        ])
        original = deepcopy(effect)
        envelope = EffectEnvelope(effect, shot(), [curve])
        self.assertEqual(envelope.sample(stamp(12))['effect']['operation']['parameters']['saturation'], .5)
        sample = envelope.sample(stamp(13))
        self.assertEqual(sample['effect']['operation']['parameters']['saturation'], 2)
        self.assertEqual(validate_document(sample['effect']), sample['effect'])
        self.assertIsNot(sample['effect'], effect)
        self.assertEqual(effect, original)
        sample['effect']['operation']['parameters']['saturation'] = 1
        self.assertEqual(effect['operation']['parameters']['saturation'], 1)

    def test_bezier_uses_explicit_timing_and_allows_value_overshoot(self):
        effect = default_effect('exposure', 'exposure-cubic')
        curve = binding(effect, 'stops', [
            {'time': stamp(10), 'value': 0, 'interpolation': 'bezier',
             'out_handle': {'time': stamp(11), 'value': 2}},
            {'time': stamp(14), 'value': 1,
             'in_handle': {'time': stamp(13), 'value': 2}},
        ])
        sample = EffectEnvelope(effect, shot(), [curve]).sample(stamp(12))
        self.assertAlmostEqual(sample['effect']['operation']['parameters']['stops'], 1.625)

    def test_rejects_nonmonotonic_bezier_time_handles_and_stale_identity(self):
        effect = default_effect('exposure', 'exposure-stale')
        curve = binding(effect, 'stops', [
            {'time': stamp(10), 'value': 0, 'interpolation': 'bezier',
             'out_handle': {'time': stamp(14), 'value': 1}},
            {'time': stamp(14), 'value': 1,
             'in_handle': {'time': stamp(13), 'value': 1}},
        ])
        with self.assertRaises(RigError):
            EffectEnvelope(effect, shot(), [curve])
        curve['keys'][0]['out_handle']['time'] = stamp(11)
        stale = deepcopy(effect); stale['version'] = '1.0.1'
        with self.assertRaises(RigError):
            EffectEnvelope(stale, shot(), [curve])

    def test_random_access_is_repeatable_and_pixel_application_uses_real_effects(self):
        grade = default_effect('color-grade', 'grade-pixels')
        curve = binding(grade, 'saturation', [
            {'time': stamp(10), 'value': 0, 'interpolation': 'linear'},
            {'time': stamp(14), 'value': 2, 'interpolation': 'linear'},
        ])
        envelope = EffectEnvelope(grade, shot(), [curve])
        times = [stamp(10), stamp(11), stamp(12), stamp(14)]
        sequential = [envelope.sample(t) for t in times]
        self.assertEqual([envelope.sample(t) for t in reversed(times)], list(reversed(sequential)))
        pixels = np.array([[[.8, .2, .1, 1.0]]], dtype=np.float64)
        graded = apply_pixels(pixels, sequential[0])
        self.assertNotEqual(graded[0, 0, :3].tolist(), pixels[0, 0, :3].tolist())
        np.testing.assert_array_equal(pixels, np.array([[[.8, .2, .1, 1.0]]]))

        bloom = default_effect('bloom', 'bloom-pixels')
        bloom_curve = binding(bloom, 'strength', [
            {'time': stamp(10), 'value': 0, 'interpolation': 'linear'},
            {'time': stamp(14), 'value': 1, 'interpolation': 'linear'},
        ])
        bloom_sample = EffectEnvelope(bloom, shot(), [bloom_curve]).sample(stamp(14))
        image = np.zeros((9, 9, 4), dtype=np.float64); image[..., 3] = 1
        image[4, 4, :3] = 4
        bloomed = apply_pixels(image, bloom_sample)
        self.assertGreater(bloomed[4, 5, 0], 0)
        self.assertEqual(bloomed[4, 5, 3], 1)


if __name__ == '__main__':
    unittest.main()
