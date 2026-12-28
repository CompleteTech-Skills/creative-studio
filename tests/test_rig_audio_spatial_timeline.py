"""Offline integration of source beats, moving stereo and timeline sheets."""
import io
import struct
import sys
import tempfile
import unittest
from unittest import mock
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audio_beat_sync import estimate_beats
from audio_spatial_3d import HEAD_RADIUS, SPEED_OF_SOUND, render_stereo
import audio_timeline_viz as timeline


class SpatialTimelineTests(unittest.TestCase):
    def assert_ear_arrivals(self, samples, starts, positions, rate):
        signed_delays = []
        for start in starts:
            window = np.abs(samples[start:start + int(rate * 0.03)].astype(float))
            arrivals = []
            expected = []
            for channel, ear_x in enumerate((-HEAD_RADIUS, HEAD_RADIUS)):
                # A relative threshold keeps the far ear's quieter leading edge
                # measurable after attenuation and PCM quantization.
                threshold = window[:, channel].max() * 0.02
                self.assertGreater(threshold, 0)
                crossings = np.flatnonzero(window[:, channel] >= threshold)
                self.assertGreater(len(crossings), 0)
                arrivals.append(start + int(crossings[0]))
                distance = np.linalg.norm(positions[start] - [ear_x, 0, 0])
                expected.append(start + distance * rate / SPEED_OF_SOUND)
                self.assertGreater(arrivals[-1], start)
                self.assertLessEqual(abs(arrivals[-1] - expected[-1]), 1.5)
            signed_delay = arrivals[1] - arrivals[0]
            signed_delays.append(signed_delay)
            self.assertLessEqual(abs(signed_delay - (expected[1] - expected[0])), 1.5)
        self.assertGreater(signed_delays[0], 0)  # Left ear is nearer.
        self.assertLess(signed_delays[-1], 0)  # Right ear is nearer.

    def test_common_head_centre_delay_is_rejected(self):
        rate, count = 8000, 8000
        starts = np.array([1000, 6000])
        mono = np.zeros(count)
        for start in starts:
            mono[start:start + 8] = 0.5
        positions = np.column_stack((np.linspace(-4, 4, count),
                                     np.zeros(count), np.ones(count)))
        # Keep channel-specific attenuation and filtering, but remove the
        # distance between ears from the renderer's arrival-time calculation.
        with mock.patch('audio_spatial_3d.HEAD_RADIUS', 0):
            stereo = render_stereo(mono, rate, positions)
        with self.assertRaises(AssertionError):
            self.assert_ear_arrivals(stereo, starts, positions, rate)

    def test_source_clock_survives_spatial_pass_and_sheets(self):
        rate, seconds = 8000, 6
        count = rate * seconds
        clock = np.arange(0.137, seconds - 0.3, 0.5)
        starts = np.rint(clock * rate).astype(int)
        mono = np.zeros(count, dtype=np.int16)
        for start in starts:
            mono[start:start + 8] = 16000  # Leave headroom for the mix.

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.wav'
            stereo_path = Path(directory) / 'stereo.wav'

            def write_pcm(path, samples, channels):
                with wave.open(str(path), 'wb') as wav:
                    wav.setnchannels(channels)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)
                    wav.writeframes(struct.pack('<' + 'h' * len(samples), *samples))

            write_pcm(source, mono.tolist(), 1)
            beats = estimate_beats(source)
            self.assertEqual(beats['status'], 'ok')
            self.assertAlmostEqual(beats['bpm'], 120, delta=1)
            self.assertEqual(len(beats['beat_times_s']), len(clock))
            np.testing.assert_allclose(beats['beat_times_s'], clock, rtol=0, atol=0.015)

            positions = np.column_stack((np.linspace(-4, 4, count),
                                         np.zeros(count), np.ones(count)))
            self.assertLess(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1))
                            * rate, SPEED_OF_SOUND)
            stereo = render_stereo(mono.astype(float) / 32768, rate, positions)
            self.assertEqual(stereo.shape, (count, 2))
            self.assertLess(np.max(np.abs(stereo)), 1)
            pcm = np.rint(stereo * 32767).astype(np.int16)
            write_pcm(stereo_path, pcm.ravel().tolist(), 2)
            with wave.open(str(stereo_path), 'rb') as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                                  wav.getnframes()), (2, 2, rate, count))
                decoded = np.array(struct.unpack('<' + 'h' * (count * 2),
                                                 wav.readframes(count))).reshape(-1, 2)
            np.testing.assert_array_equal(decoded, pcm)

            # The source clock is emission time; the nearer ear hears it first.
            self.assert_ear_arrivals(decoded, starts, positions, rate)
            early = np.sum(decoded[starts[0]:starts[0] + 240].astype(float) ** 2, axis=0)
            late = np.sum(decoded[starts[-1]:starts[-1] + 240].astype(float) ** 2, axis=0)
            self.assertGreater(early[0], early[1] * 2)
            self.assertGreater(late[1], late[0] * 2)

            options = dict(beats=beats['beat_times_s'], width=1000, height=200)
            svg, png = timeline.render(stereo_path, **options)
            self.assertEqual((svg, png), timeline.render(stereo_path, **options))
            markers = ET.fromstring(svg).findall('.//{*}line[@class="beat"]')
            self.assertEqual(len(markers), len(clock))
            image = Image.open(io.BytesIO(png)).convert('RGB')
            for marker, source_time in zip(markers, clock):
                x = int(marker.get('x1'))
                self.assertEqual(marker.get('x1'), marker.get('x2'))
                self.assertLessEqual(abs(x - (40 + source_time * 920 / seconds)), 3)
                self.assertEqual(image.getpixel((x, 55)), timeline.BEAT_COLOR)


if __name__ == '__main__':
    unittest.main()
