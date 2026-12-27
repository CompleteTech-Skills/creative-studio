import io
import array
import math
import struct
import sys
from pathlib import Path
import unittest
from unittest import mock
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
                    samples = struct.unpack('=' + 'h' * (len(raw) // 2), raw)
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

    def test_big_endian_host_writes_little_endian_data(self):
        expected = self.render(channels=2)
        native_array = array.array
        native_byteorder = sys.byteorder

        def big_endian_array(*args):
            result = native_array(*args)
            if native_byteorder == 'little':
                result.byteswap()
            return result

        with mock.patch('array.array', side_effect=big_endian_array), \
                mock.patch.object(sys, 'byteorder', 'big'):
            actual = self.render(channels=2)

        # The writer emits a fixed WAV header followed by the PCM data chunk.
        self.assertEqual(actual[:44], expected[:44])
        self.assertEqual(actual[44:], expected[44:])
        with wave.open(io.BytesIO(expected), 'rb') as wav:
            native = wav.readframes(wav.getnframes())
        samples = struct.unpack('=' + 'h' * (len(native) // 2), native)
        self.assertEqual(actual[44:], struct.pack('<' + 'h' * len(samples), *samples))

    def test_invalid_parameters(self):
        base = dict(kind='wind', duration=1, sample_rate=8000, channels=1,
                    seed=1, overlap=0.1)
        for changes in (dict(kind='surf'), dict(duration=0), dict(duration=61),
                        dict(duration=10**400),
                        dict(duration=float('nan')), dict(sample_rate=0),
                        dict(sample_rate=8000.5), dict(channels=3), dict(seed=1.5),
                        dict(overlap=0), dict(overlap=0.5), dict(overlap=1),
                        dict(overlap=0.00025), dict(overlap=0.009),
                        dict(overlap=1e308), dict(overlap=10**400),
                        dict(overlap=float('nan')), dict(overlap=0.49999),
                        dict(overlap=float('inf'))):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    synthesize_wav(**(base | changes))

    def test_minimum_overlap_smooths_the_whole_transition(self):
        for sample_rate in (8000, 96000):
            for kind in ('wind', 'rain'):
                for channels in (1, 2):
                    with self.subTest(sample_rate=sample_rate, kind=kind, channels=channels):
                        fade = math.ceil(sample_rate * 0.01)
                        data = synthesize_wav(kind, duration=1, sample_rate=sample_rate,
                                              channels=channels, seed=7, overlap=0.01)
                        with wave.open(io.BytesIO(data), 'rb') as wav:
                            raw = wav.readframes(wav.getnframes())
                        samples = struct.unpack('=' + 'h' * (len(raw) // 2), raw)
                        for channel in range(channels):
                            values = samples[channel::channels]
                            diffs = [abs(b - a) for a, b in zip(values, values[1:])]
                            ordinary = diffs[fade:]
                            rms = math.sqrt(sum(x * x for x in ordinary) / len(ordinary))
                            transition = [abs(values[0] - values[-1])] + diffs[:fade]
                            self.assertLessEqual(max(transition), 5 * rms + 2)
                        with self.assertRaises(ValueError):
                            synthesize_wav(kind, duration=1, sample_rate=sample_rate,
                                           channels=channels, seed=7,
                                           overlap=(fade - 1) / sample_rate)

    def test_fractional_duration_rounds_to_frame_count(self):
        data = synthesize_wav('rain', duration=1.2345, sample_rate=8000,
                              channels=2, seed=2, overlap=0.1)
        with wave.open(io.BytesIO(data), 'rb') as wav:
            self.assertEqual(wav.getnframes(), round(1.2345 * 8000))


if __name__ == '__main__':
    unittest.main()
