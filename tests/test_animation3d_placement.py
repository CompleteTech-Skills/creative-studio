"""Placement timing maps exact timeline seeks into immutable clip source time."""
import hashlib
import json
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_placement import sample_placement
from rig_errors import RigError


class PlacementTimeTests(unittest.TestCase):
    def setUp(self):
        self.clip = dict(schema_version=1, kind='animation_clip_3d', id='walk', version='2.1.0',
                         fps={'numerator': 24, 'denominator': 1}, duration_frames=20,
                         loop_mode='once')
        self.source = json.dumps(self.clip, sort_keys=True, separators=(',', ':')).encode()
        self.placement = dict(
            id='walk-on-shot',
            layer_id='body',
            clip=dict(id='walk', version='2.1.0', path='clips/walk.json',
                      sha256=hashlib.sha256(self.source).hexdigest(), kind='clip'),
            actor_id='hero', start_frame=10, duration_frames=16,
            blend_in_frames=0, blend_out_frames=0,
            weight=1,
            source_in_frame=2, source_out_frame=14,
            playback_rate={'numerator': 1, 'denominator': 1}, reverse=False,
            loop_override='once', enabled=True,
        )

    def sample(self, frame, *, timeline_fps=None, terminal=False, placement=None, clip=None, source=None):
        return sample_placement(placement or self.placement, clip or self.clip,
                                self.source if source is None else source,
                                {'frame': frame}, timeline_fps or {'numerator': 24, 'denominator': 1},
                                terminal=terminal)

    def test_unequal_timeline_and_clip_rates_with_playback_rate_are_exact(self):
        self.clip['fps'] = {'numerator': 30, 'denominator': 1}
        self.source = json.dumps(self.clip, sort_keys=True, separators=(',', ':')).encode()
        self.placement['clip']['sha256'] = hashlib.sha256(self.source).hexdigest()
        self.placement['playback_rate'] = {'numerator': 3, 'denominator': 2}
        # At 25 fps, 5 timeline frames = 1/5 sec; x 3/2 = 3/10 sec = 9 clip frames.
        self.assertEqual(self.sample(15, timeline_fps={'numerator': 25, 'denominator': 1}),
                         {'frame': 11, 'subframe_ticks': 0})  # source-in 2 + 9

    def test_reverse_trim_uses_the_exclusive_source_out_as_its_start(self):
        self.placement.update(source_in_frame=3, source_out_frame=8, reverse=True)
        self.assertEqual(self.sample(10), {'frame': 7, 'subframe_ticks': 0})
        self.assertEqual(self.sample(11), {'frame': 6, 'subframe_ticks': 0})
        self.assertEqual(self.sample(14), {'frame': 3, 'subframe_ticks': 0})

    def test_once_is_half_open_and_terminal_access_is_explicit(self):
        self.placement.update(duration_frames=12, source_in_frame=2, source_out_frame=8, playback_rate={'numerator': 1, 'denominator': 2})
        # 11 timeline frames at half speed traverses 5.5 source frames.
        self.assertEqual(self.sample(21), {'frame': 7, 'subframe_ticks': 500000})
        self.assertIsNone(self.sample(22))
        self.assertEqual(self.sample(22, terminal=True), {'frame': 8, 'subframe_ticks': 0})
        self.assertIsNone(self.sample(23, terminal=True))

    def test_once_holds_its_last_sample_after_source_exhaustion(self):
        self.placement.update(duration_frames=20, source_in_frame=2, source_out_frame=8,
                              playback_rate={'numerator': 1, 'denominator': 2})
        # Source reaches its exclusive end after 12 timeline frames; later
        # positions remain at the explicit trim terminal (frame 8).
        self.assertEqual(self.sample(24), {'frame': 8, 'subframe_ticks': 0})
        self.assertEqual(self.sample(30, terminal=True), {'frame': 8, 'subframe_ticks': 0})

    def test_loop_uses_modulo_of_trim_span_for_arbitrary_seek(self):
        self.placement.update(duration_frames=2_000_000, source_in_frame=4,
                              source_out_frame=7, loop_override='loop')
        self.assertEqual(self.sample(10), {'frame': 4, 'subframe_ticks': 0})
        self.assertEqual(self.sample(13), {'frame': 4, 'subframe_ticks': 0})
        # 1,000,000 elapsed clip frames wraps to offset 1 in a three-frame span.
        self.assertEqual(self.sample(1000010), {'frame': 5, 'subframe_ticks': 0})

    def test_ping_pong_turnaround_does_not_duplicate_the_terminal_sample(self):
        self.placement.update(source_in_frame=2, source_out_frame=5, loop_override='ping_pong')
        self.assertEqual([self.sample(10 + n)['frame'] for n in range(7)], [2, 3, 4, 3, 2, 3, 4])

    def test_single_frame_span_stays_on_its_only_sample_in_loop_modes(self):
        self.placement.update(duration_frames=2_000_000, source_in_frame=6, source_out_frame=7,
                              loop_override='ping_pong')
        self.assertEqual([self.sample(n)['frame'] for n in (10, 11, 25, 1000000)], [6, 6, 6, 6])

    def test_disabled_or_outside_placement_is_inactive(self):
        self.placement['enabled'] = False
        self.assertIsNone(self.sample(10))
        self.placement['enabled'] = True
        self.assertIsNone(self.sample(9))
        self.assertIsNone(self.sample(26))

    def test_shuffled_repeated_large_seeks_are_pure(self):
        self.placement.update(duration_frames=2_000_000, source_in_frame=1,
                              source_out_frame=9, loop_override='ping_pong')
        rng = random.Random(137)
        seeks = [10 + rng.randrange(1_900_000) for _ in range(40)]
        seeks.extend((10, 17, 1000003, 11, 999999, 10, 1000003))
        first_order = dict(zip(seeks, [self.sample(t) for t in seeks]))
        shuffled = seeks.copy()
        rng.shuffle(shuffled)
        second_order = dict(zip(shuffled, [self.sample(t) for t in shuffled]))
        self.assertEqual(first_order, second_order)
        self.assertTrue(all(value is not None for value in first_order.values()))

    def test_tampered_bytes_and_identity_or_version_mismatch_are_refused(self):
        tampered = self.source + b' '
        with self.assertRaises(RigError):
            self.sample(10, source=tampered)
        for field, value in (('id', 'different'), ('version', '2.1.1')):
            changed = dict(self.clip, **{field: value})
            with self.subTest(field=field), self.assertRaises(RigError):
                self.sample(10, clip=changed)

    def test_unsupported_or_unrepresentable_timing_is_refused(self):
        for playback_rate in ({'numerator': 0, 'denominator': 1}, {'numerator': 1, 'denominator': 0}):
            with self.subTest(playback_rate=playback_rate), self.assertRaises(RigError):
                self.sample(10, placement=dict(self.placement, playback_rate=playback_rate))
        self.clip['loop_mode'] = 'hold'
        self.source = json.dumps(self.clip, sort_keys=True, separators=(',', ':')).encode()
        self.placement['clip']['sha256'] = hashlib.sha256(self.source).hexdigest()
        unsupported = dict(self.placement, loop_override='inherit')
        with self.assertRaises(RigError):
            self.sample(10, placement=unsupported)
        # 1/7 sec cannot be represented in the exact 1e-6-frame tick clock.
        with self.assertRaises(RigError):
            self.sample(11, timeline_fps={'numerator': 7, 'denominator': 1})


if __name__ == '__main__':
    unittest.main()
