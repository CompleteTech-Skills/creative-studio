import tempfile
import subprocess
import sys
import unittest
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audio_beat_sync import estimate_beats, snap_timeline_to_beats, MAX_DURATION_SECONDS


class BeatSyncTests(unittest.TestCase):
    def test_delivery_discovery_without_checkout_on_path(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, unittest; "
            "sys.path[:] = [p for p in sys.path if p != sys.argv[1]]; "
            "sys.path.insert(0, sys.argv[1] + '/scripts'); "
            "loader = unittest.TestLoader(); "
            "suite = loader.discover(sys.argv[1] + '/tests', "
            "pattern='test_rig_audio_beat_sync.py'); "
            "assert suite.countTestCases() > 0; "
            "assert not loader.errors, loader.errors"
        )
        subprocess.run([sys.executable, '-I', '-c', code, str(root)],
                       cwd=root / 'scripts', check=True)

    def write_wav(self, samples, rate):
        tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink)
        with wave.open(tmp.name, 'wb') as wav:
            wav.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(np.asarray(samples, dtype='<i2').tobytes())
        return tmp.name

    def test_click_tracks(self):
        for bpm, rate, stereo in [(120, 22050, False), (96, 44100, True)]:
            with self.subTest(bpm=bpm, rate=rate):
                times = np.arange(0.137, 10, 60 / bpm)
                samples = np.zeros(rate * 11, dtype=np.int16)
                for time in times:
                    start = round(time * rate)
                    samples[start:start + 8] = 20000
                if stereo:
                    samples = np.column_stack((samples // 100, -samples))
                result = estimate_beats(self.write_wav(samples, rate))
                self.assertEqual(result['status'], 'ok')
                self.assertAlmostEqual(result['bpm'], bpm, delta=1)
                self.assertEqual(len(result['beat_times_s']), len(times))
                np.testing.assert_allclose(result['beat_times_s'], times, atol=0.015)

    def test_dc_offsets_preserve_click_times(self):
        rate = 16384
        clicks = np.arange(rate // 2, rate * 11, rate // 2)
        track = np.zeros(rate * 11, dtype=np.int16)
        for amplitude in (20000, 250):
            track[clicks] = amplitude
            constant = np.full_like(track, 2000)
            for name, samples in [
                ('constant channel', np.column_stack((constant, track))),
                ('opposite offsets', np.column_stack((track - 3000, constant))),
                ('mono offset', track + 2000),
            ]:
                with self.subTest(case=name, amplitude=amplitude):
                    result = estimate_beats(self.write_wav(samples, rate))
                    self.assertEqual(result['status'], 'ok')
                    self.assertAlmostEqual(result['bpm'], 120, delta=1)
                    self.assertEqual(len(result['beat_times_s']), len(clicks))
                    np.testing.assert_allclose(result['beat_times_s'], clicks / rate,
                                               rtol=0, atol=0.015)

    def test_half_tempo_autocorrelation_peak(self):
        rate = 32000
        clicks = 4384 + 16000 * np.arange(20)
        samples = np.zeros(rate * 11, dtype=np.int16)
        samples[clicks] = 20000
        result = estimate_beats(self.write_wav(samples, rate))
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['bpm'], 120, delta=1)
        np.testing.assert_allclose(result['beat_times_s'], clicks / rate, atol=0.015)

    def test_fast_clicks_have_distinct_ordered_times(self):
        rate = 8000
        clicks = 1096 + 2400 * np.arange(33)
        samples = np.zeros(rate * 11, dtype=np.int16)
        samples[clicks] = 20000
        result = estimate_beats(self.write_wav(samples, rate))
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['bpm'], 200, delta=1)
        times = result['beat_times_s']
        self.assertTrue(np.all(np.diff(times) > 0))
        np.testing.assert_allclose(times, clicks / rate, atol=0.015)

    def test_tempo_outside_supported_range(self):
        rate = 8000
        clicks = 1096 + 2304 * np.arange(33)
        samples = np.zeros(rate * 11, dtype=np.int16)
        samples[clicks] = 20000
        result = estimate_beats(self.write_wav(samples, rate))
        self.assertEqual(result, {'status': 'insufficient_signal', 'bpm': None,
                                  'beat_times_s': []})

    def test_silence_is_explicit(self):
        result = estimate_beats(self.write_wav(np.zeros(16000, dtype=np.int16), 16000))
        self.assertEqual(result['status'], 'insufficient_signal')
        self.assertIsNone(result['bpm'])
        self.assertEqual(result['beat_times_s'], [])

    def test_other_pcm_widths_and_short_signal(self):
        for width in (1, 3, 4):
            with self.subTest(width=width):
                tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                tmp.close()
                self.addCleanup(Path(tmp.name).unlink)
                with wave.open(tmp.name, 'wb') as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(width)
                    wav.setframerate(8000)
                    wav.writeframes((b'\x80' if width == 1 else b'\x00' * width) * 8000)
                self.assertEqual(estimate_beats(tmp.name)['status'], 'insufficient_signal')
        self.assertEqual(estimate_beats(self.write_wav(np.zeros(10), 8000))['status'],
                         'insufficient_signal')

    def test_rejects_unsupported_channels(self):
        with self.assertRaises(ValueError):
            estimate_beats(self.write_wav(np.zeros((8000, 3)), 8000))

    def test_duration_is_bounded(self):
        samples = np.zeros((MAX_DURATION_SECONDS + 1) * 8000, dtype=np.int16)
        with self.assertRaises(ValueError):
            estimate_beats(self.write_wav(samples, 8000))


    def test_estimated_120_bpm_grid_snaps_each_cut_within_one_frame(self):
        rate = 22050
        clicks = np.arange(0.137, 10, 0.5)
        samples = np.zeros(rate * 11, dtype=np.int16)
        for time in clicks:
            start = round(time * rate)
            samples[start:start + 8] = 20000
        estimated = estimate_beats(self.write_wav(samples, rate))
        self.assertEqual(estimated['status'], 'ok')
        cuts = [float(time + 0.025) for time in clicks]
        result = snap_timeline_to_beats(cuts, estimated['beat_times_s'], Fraction(24, 1))
        self.assertEqual(len(result['events']), len(cuts))
        for cut, beat, event in zip(cuts, clicks, result['events']):
            self.assertAlmostEqual(event['original_time_s'], cut)
            self.assertLessEqual(abs(event['proposed_time_s'] - float(beat)), 1 / 24)
            self.assertAlmostEqual(event['offset_s'], event['proposed_time_s'] - cut)

    def test_half_frame_ties_choose_earlier_frame_and_earlier_beat(self):
        result = snap_timeline_to_beats([0.25, 1.0], [0.25, 0.5, 1.5], 2)
        self.assertEqual([event['proposed_frame'] for event in result['events']], [0, 1])
        self.assertEqual(result['events'][0]['proposed_time_s'], 0.0)
        self.assertEqual(result['events'][1]['proposed_time_s'], 0.5)

    def test_fractional_rate_uses_exact_frame_arithmetic(self):
        fps = Fraction(24000, 1001)
        frames = (0, 240, 480, 24000)
        beats = [frame * 1001 / 24000 for frame in frames]
        cuts = [beat + 0.004 for beat in beats]
        result = snap_timeline_to_beats(cuts, beats, fps)
        self.assertEqual(result['fps'], '24000/1001')
        self.assertEqual([event['proposed_frame'] for event in result['events']], list(frames))
        for event, frame in zip(result['events'], frames):
            self.assertAlmostEqual(event['proposed_time_s'], frame * 1001 / 24000,
                                   delta=1e-12)

    def test_silence_grid_preserves_cuts_and_bad_grids_are_rejected(self):
        silent = estimate_beats(self.write_wav(np.zeros(16000, dtype=np.int16), 16000))
        result = snap_timeline_to_beats([0.1, 0.2], silent['beat_times_s'], 24)
        self.assertEqual([event['proposed_time_s'] for event in result['events']], [0.1, 0.2])
        for beats in ([0.0, 0.5, 0.5], [0.0, float('nan')], [0.5, 0.0]):
            with self.subTest(beats=beats), self.assertRaises(ValueError):
                snap_timeline_to_beats([0.1], beats, 24)
        for cuts in ([-0.1], [float('inf')]):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                snap_timeline_to_beats(cuts, [0.0, 0.5], 24)


    def test_late_cuts_have_no_accumulated_drift_and_repeated_ids_survive(self):
        fps = Fraction(24000, 1001)
        frames = [0, 1, 2, 1000, 1001, 1002, 24000, 24001]
        beats = [frame * 1001 / 24000 for frame in frames]
        cuts = [beat + 0.001 for beat in beats]
        ids = ['same', 'same', 'third', 'late', 'late', 'x', 'end', 'end']
        result = snap_timeline_to_beats(cuts, beats, fps, event_ids=ids)
        self.assertEqual([event['event_id'] for event in result['events']], ids)
        self.assertEqual([event['proposed_frame'] for event in result['events']], frames)
        self.assertEqual([event['index'] for event in result['events']], list(range(len(cuts))))

    def test_collapsed_and_reordered_cut_intervals_are_reported(self):
        collapsed = snap_timeline_to_beats([0.1, 0.2], [0.0, 0.5], 2)
        self.assertEqual(collapsed['interval_issues'], [
            {'kind': 'collapsed', 'from_index': 0, 'to_index': 1,
             'from_frame': 0, 'to_frame': 0},
        ])
        reordered = snap_timeline_to_beats([0.6, 0.1], [0.0, 0.5], 2)
        self.assertEqual(reordered['interval_issues'], [
            {'kind': 'reordered', 'from_index': 0, 'to_index': 1,
             'from_frame': 1, 'to_frame': 0},
        ])


if __name__ == '__main__':
    unittest.main()
