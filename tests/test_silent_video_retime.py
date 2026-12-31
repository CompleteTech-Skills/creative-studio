"""Exact inventory-only frame selection for silent video rate conversion."""
from fractions import Fraction
import hashlib
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video_retime as retime


class SilentVideoRetimeTests(unittest.TestCase):
    def source(self, count, rate):
        frames = []
        for index in range(count):
            digest = hashlib.sha256(f'frame-{index}'.encode()).hexdigest()
            frames.append({'index': index, 'path': f'frame-{index:06}.png',
                           'sha256': digest, 'bytes': index + 1})
        return {'schema_version': 1, 'kind': 'silent-frame-source', 'origin': 'synthetic',
                'format': 'png', 'precision': 8, 'alpha': 'opaque',
                'color': 'untagged-sdr', 'width': 64, 'height': 48,
                'fps': {'numerator': rate[0], 'denominator': rate[1]}, 'frames': frames}

    def test_identity_preserves_every_inventory_record(self):
        src = self.source(7, (24, 1))
        result = retime.retime_inventory(src, {'numerator': 24, 'denominator': 1})
        self.assertEqual(result['source_indices'], list(range(7)))
        self.assertEqual(result['output_count'], 7)
        self.assertEqual(result['dropped_frames'], 0)
        self.assertEqual(result['repeated_frames'], 0)
        self.assertEqual([f['source_frame']['sha256'] for f in result['frames']],
                         [f['sha256'] for f in src['frames']])
        self.assertEqual(result['output_times'], [Fraction(i, 24) for i in range(7)])

    def test_doubling_repeats_nearest_source_and_counts_repeats(self):
        src = self.source(4, (24, 1))
        result = retime.retime_inventory(src, {'numerator': 48, 'denominator': 1}, 'nearest_ties_up')
        self.assertEqual(result['source_indices'], [0, 1, 1, 2, 2, 3, 3, 3])
        self.assertEqual(result['repeated_frames'], 4)
        self.assertEqual(result['dropped_frames'], 0)
        self.assertEqual(result['frames'][2]['source_frame']['sha256'], src['frames'][1]['sha256'])

    def test_halving_drops_unselected_source_frames(self):
        src = self.source(8, (48, 1))
        result = retime.retime_inventory(src, {'numerator': 24, 'denominator': 1}, 'nearest_ties_up')
        self.assertEqual(result['source_indices'], [0, 2, 4, 6])
        self.assertEqual(result['dropped_frames'], 4)
        self.assertEqual(result['repeated_frames'], 0)

    def test_floor_policy_and_tie_handling_are_explicit(self):
        src = self.source(4, (24, 1))
        nearest = retime.retime_inventory(src, {'numerator': 48, 'denominator': 1}, 'nearest_ties_up')
        floor = retime.retime_inventory(src, {'numerator': 48, 'denominator': 1}, 'floor')
        self.assertEqual(nearest['source_indices'], [0, 1, 1, 2, 2, 3, 3, 3])
        self.assertEqual(floor['source_indices'], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertIn('tie', nearest['rounding'].lower())
        self.assertIn('terminal', nearest['terminal_boundary'].lower())

    def test_short_clip_excludes_terminal_boundary(self):
        src = self.source(1, (24, 1))
        result = retime.retime_inventory(src, {'numerator': 48, 'denominator': 1}, 'nearest_ties_up')
        self.assertEqual(result['output_count'], 2)
        self.assertEqual(result['output_times'], [Fraction(0), Fraction(1, 48)])
        self.assertTrue(all(time < Fraction(1, 24) for time in result['output_times']))

    def test_long_fractional_rate_matches_independent_time_calculation(self):
        src = self.source(12000, (24000, 1001))
        out_rate = Fraction(30000, 1001)
        result = retime.retime_inventory(src, {'numerator': 30000, 'denominator': 1001}, 'nearest_ties_up')
        duration = Fraction(len(src['frames']), 1) / Fraction(24000, 1001)
        count = (duration.numerator * out_rate.numerator + duration.denominator * out_rate.denominator - 1) // (duration.denominator * out_rate.denominator)
        self.assertEqual(result['output_count'], count)
        expected = []
        for output_index in range(count):
            # Independent exact presentation-time calculation; ties choose later frame.
            t = Fraction(output_index, 1) / out_rate
            position = t * Fraction(24000, 1001)
            index = (2 * position.numerator + position.denominator) // (2 * position.denominator)
            expected.append(min(index, len(src['frames']) - 1))
        self.assertEqual(result['source_indices'], expected)
        self.assertEqual(result['output_times'], [Fraction(i, 1) / out_rate for i in range(count)])

    def test_rate_change_requires_supported_policy(self):
        src = self.source(5, (24, 1))
        for policy in (None, 'nearest', 'linear', ''):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                retime.retime_inventory(src, {'numerator': 30, 'denominator': 1}, policy)

    def test_invalid_rates_and_expansion_rejected_before_mapping(self):
        src = self.source(3, (24, 1))
        for rate in ({'numerator': 0, 'denominator': 1},
                     {'numerator': 24, 'denominator': 0},
                     {'numerator': True, 'denominator': 1},
                     {'numerator': 24, 'denominator': -1}):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                retime.retime_inventory(src, rate, 'nearest_ties_up')
        with self.assertRaises(ValueError):
            retime.retime_inventory(src, {'numerator': 240000, 'denominator': 1},
                                    'nearest_ties_up', max_output_frames=10)


if __name__ == '__main__':
    unittest.main()
