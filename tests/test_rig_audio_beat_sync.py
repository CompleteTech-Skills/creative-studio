import tempfile
import subprocess
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audio_beat_sync import estimate_beats, MAX_DURATION_SECONDS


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


if __name__ == '__main__':
    unittest.main()
