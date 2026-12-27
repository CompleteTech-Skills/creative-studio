"""Tests for the isolated, frame-aligned sidechain stage."""
import copy
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from production_ducking import duck_effects


class DuckingTests(unittest.TestCase):
    def test_sustained_speech_and_recovery(self):
        dialogue = [[0.6, -0.6]] * 2000 + [[0.0, 0.0]] * 1000
        effects = [[math.sin(i * .17), .5 * math.sin(i * .17)] for i in range(3000)]
        originals = copy.deepcopy((dialogue, effects))
        output, state = duck_effects(dialogue, effects, 1000, attack_ms=20,
                                     release_ms=100, duck_db=12, threshold=0.1)
        before = sum(frame[0] ** 2 for frame in effects[1000:2000])
        after = sum(frame[0] ** 2 for frame in output[1000:2000])
        self.assertAlmostEqual(10 * math.log10(after / before), -12, delta=.5)
        self.assertEqual(len(output), len(dialogue))
        self.assertEqual((dialogue, effects), originals)
        self.assertTrue(all(abs(frame[1] - frame[0] * .5) < 1e-12 for frame in output))
        gains = [output[i][0] / effects[i][0] for i in range(2001, 2999) if abs(effects[i][0]) > .1]
        self.assertTrue(all(a <= b for a, b in zip(gains, gains[1:])))
        self.assertGreater(gains[-1], .999)
        self.assertLess(state[0], 0.0001)

    def test_silence_zero_attenuation_and_blocks(self):
        dialogue = [[0.4] if i % 91 < 55 else [0.0] for i in range(1000)]
        effects = [[.8, -.2] for _ in dialogue]
        kwargs = dict(sample_rate=8000, attack_ms=4, release_ms=30, duck_db=9, threshold=.1)
        whole, final_state = duck_effects(dialogue, effects, **kwargs)
        pieces, state = [], 0.0
        for a, b in zip([0, 1, 53, 107, 509, 777], [1, 53, 107, 509, 777, 1000]):
            block, state = duck_effects(dialogue[a:b], effects[a:b], state=state, **kwargs)
            pieces.extend(block)
        self.assertEqual(pieces, whole)
        self.assertEqual(state, final_state)
        self.assertEqual(duck_effects([[0.0]] * 3, effects[:3], **kwargs)[0], effects[:3])
        kwargs['duck_db'] = 0
        self.assertEqual(duck_effects(dialogue, effects, **kwargs)[0], effects)

    def test_sine_rms_threshold_and_irregular_blocks(self):
        rate = 48000
        count = rate // 2
        dialogue = [[.15 * math.sin(2 * math.pi * 1000 * i / rate)]
                    for i in range(count)]
        effects = [[1.0, -.5] for _ in dialogue]
        kwargs = dict(sample_rate=rate, attack_ms=20, release_ms=20,
                      duck_db=12, threshold=.1)
        whole, final = duck_effects(dialogue, effects, **kwargs)
        self.assertAlmostEqual(20 * math.log10(whole[-1][0]), -12, delta=.1)
        parts, state = [], 0.0
        boundaries = [0, 1, 17, 48, 1001, 8753, count]
        for start, end in zip(boundaries, boundaries[1:]):
            block, state = duck_effects(dialogue[start:end], effects[start:end],
                                        state=state, **kwargs)
            parts.extend(block)
        self.assertEqual(parts, whole)
        self.assertEqual(state, final)
        quiet = [[sample[0] * .5] for sample in dialogue]
        out, _ = duck_effects(quiet, effects, **kwargs)
        self.assertEqual(out[-1], effects[-1])

    def test_detector_state_survives_empty_blocks_and_recovers(self):
        kwargs = dict(sample_rate=48000, attack_ms=20, release_ms=20,
                      duck_db=12, threshold=.1)
        voice = [[.15 * math.sin(2 * math.pi * 1000 * i / 48000)]
                 for i in range(12000)]
        _, state = duck_effects(voice, [[1.0]] * len(voice), **kwargs)
        empty, resumed = duck_effects([], [], state=state, **kwargs)
        self.assertEqual(empty, [])
        self.assertEqual(resumed, state)
        output, _ = duck_effects([[0.0]] * 12000, [[1.0]] * 12000,
                                 state=resumed, **kwargs)
        self.assertGreater(output[-1][0], .999)

    def test_zero_threshold_is_rejected(self):
        for threshold in (0, Fraction(1, 10**400)):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, 'threshold'):
                duck_effects([[0.5]], [[1.0]], 48000, threshold=threshold)

    def test_silence_releases_when_detector_decay_rounds_away(self):
        tiny = math.ulp(0.0)
        _, (envelope, detector) = duck_effects(
            [[0.0]], [[1.0]], 48000, threshold=tiny, state=(1.0, 2 * tiny))
        self.assertLessEqual(detector, tiny)
        self.assertLess(envelope, 1.0)

    def test_maximum_detector_remains_finite_across_blocks(self):
        maximum = sys.float_info.max
        _, state = duck_effects([[maximum]], [[1.0]], 8020,
                                state=(0.0, maximum))
        self.assertEqual(state[1], maximum)
        _, resumed = duck_effects([[0.0]], [[1.0]], 8020, state=state)
        self.assertTrue(math.isfinite(resumed[1]))
        self.assertLess(resumed[1], maximum)

    def test_invalid_inputs(self):
        args = ([[.5]], [[.5, -.5]], 1000)
        for kwargs in ({'sample_rate': 0}, {'sample_rate': float('nan')},
                       {'attack_ms': 0}, {'release_ms': -1}, {'attack_ms': float('inf')},
                       {'duck_db': -1}, {'duck_db': float('nan')}, {'threshold': -1},
                       {'threshold': float('inf')}, {'state': -1}, {'state': float('nan')},
                       {'state': (0.5, -1)}, {'state': (2, 0)},
                       {'state': (0, float('inf'))}, {'state': (0,)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                if 'sample_rate' in kwargs:
                    duck_effects(*args[:2], **kwargs)
                else:
                    duck_effects(*args, **kwargs)
        for dialogue, effects in [([[.1]], []), ([[]], [[.1]]), ([[.1]], [[]]),
                                  ([[.1], [.2, .3]], [[.1], [.2]]),
                                  ([[.1], [.2]], [[.1], [.2, .3]]),
                                  ([[float('nan')]], [[.1]]), ([[.1]], [[float('inf')]])]:
            with self.subTest(dialogue=dialogue, effects=effects), self.assertRaises(ValueError):
                duck_effects(dialogue, effects, 1000)

    def test_attack_and_time_constants_follow_sample_rate(self):
        for rate in (1000, 8000):
            count = rate // 10
            output, _ = duck_effects([[.5]] * count, [[1.0]] * count, rate,
                                     attack_ms=20, release_ms=100, duck_db=12)
            gains = [frame[0] for frame in output]
            self.assertTrue(all(a >= b for a, b in zip(gains, gains[1:])))
            # Detector crosses .05 after the mean-square average rises above it.
            crossing = next(i for i, gain in enumerate(gains) if gain < 1)
            index = crossing + rate // 50 - 1
            expected = 1 - (1 - 10 ** (-12 / 20)) * (1 - math.exp(-1))
            self.assertAlmostEqual(gains[index], expected, places=12)

    def test_empty_block_preserves_state(self):
        self.assertEqual(duck_effects([], [], 48000, state=.25), ([], .25))


if __name__ == '__main__':
    unittest.main()
