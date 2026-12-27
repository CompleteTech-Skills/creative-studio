import io
import math
import struct
import sys
from pathlib import Path
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audio_soundscape import synthesize_wav


class SoundscapeTests(unittest.TestCase):
    def render(self, kind='wind', seed=17, channels=1):
        return synthesize_wav(kind, duration=2, sample_rate=8000,
                              channels=channels, seed=seed, overlap=0.15)

    def test_pcm_determinism_and_loop_quality(self):
        for kind in ('wind', 'rain'):
            for channels in (1, 2):
                with self.subTest(kind=kind, channels=channels):
                    data = self.render(kind, channels=channels)
                    self.assertEqual(data, self.render(kind, channels=channels))
                    self.assertNotEqual(data, self.render(kind, seed=18, channels=channels))
                    with wave.open(io.BytesIO(data), 'rb') as wav:
                        self.assertEqual((wav.getnchannels(), wav.getsampwidth(),
                                          wav.getframerate(), wav.getnframes()),
                                         (channels, 2, 8000, 16000))
                        raw = wav.readframes(wav.getnframes())
                    samples = struct.unpack('<' + 'h' * (len(raw) // 2), raw)
                    for channel in range(channels):
                        values = samples[channel::channels]
                        self.assertLess(abs(sum(values) / len(values)), 1)
                        self.assertLess(max(map(abs, values)), 32767)
                        twice = values + values
                        diffs = [abs(b - a) for a, b in zip(twice, twice[1:])]
                        seam = diffs[len(values) - 1]
                        internal = diffs[:len(values) - 1]
                        self.assertLessEqual(seam, max(internal))
                        self.assertLessEqual(seam, 5 * math.sqrt(sum(x*x for x in internal) / len(internal)) + 2)

    def test_invalid_parameters(self):
        base = dict(kind='wind', duration=1, sample_rate=8000, channels=1,
                    seed=1, overlap=0.1)
        for changes in (dict(kind='surf'), dict(duration=0), dict(duration=61),
                        dict(duration=float('nan')), dict(sample_rate=0),
                        dict(sample_rate=8000.5), dict(channels=3), dict(seed=1.5),
                        dict(overlap=0), dict(overlap=0.5), dict(overlap=1),
                        dict(overlap=float('inf'))):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    synthesize_wav(**(base | changes))

    def test_fractional_duration_rounds_to_frame_count(self):
        data = synthesize_wav('rain', duration=1.2345, sample_rate=8000,
                              channels=2, seed=2, overlap=0.1)
        with wave.open(io.BytesIO(data), 'rb') as wav:
            self.assertEqual(wav.getnframes(), round(1.2345 * 8000))


if __name__ == '__main__':
    unittest.main()
