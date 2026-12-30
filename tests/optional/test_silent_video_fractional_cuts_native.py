"""Actual FFmpeg tests for fractional-rate synthetic shot cuts."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import silent_video as video

MEDIA_AVAILABLE = bool(shutil.which('ffmpeg') and shutil.which('ffprobe') and
                       video.secure_publication_supported())
if os.environ.get('HATCH_SILENT_MEDIA_TEST') == '1' and not MEDIA_AVAILABLE:
    raise RuntimeError('HATCH_SILENT_MEDIA_TEST requires real FFmpeg and ffprobe')

RATES = ((24000, 1001), (30000, 1001), (60000, 1001))
PROFILES = ('h264-mp4', 'vp9-webm')
SHOT_COLORS = ((225, 35, 30), (25, 205, 45), (30, 55, 220))
FRAME_COLORS = tuple((25 + i * 17, 230 - i * 13, 35 + i * 11) for i in range(12))
FRAME_COUNT = 12


@unittest.skipUnless(MEDIA_AVAILABLE, 'FFmpeg/ffprobe integration tools unavailable')
class FractionalCutsNative(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-fractional-cuts-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def tool(self, name, *args):
        result = subprocess.run([shutil.which(name), '-v', 'error', *map(str, args)],
                                capture_output=True, timeout=120, check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        return result.stdout

    def make_sequence(self, width, height):
        paths = []
        for index in range(FRAME_COUNT):
            shot = index // 4
            image = Image.new('RGB', (width, height), SHOT_COLORS[shot])
            draw = ImageDraw.Draw(image)
            # A persistent large shot patch and a distinct frame-number patch
            # make both cut locations and every frame independently readable.
            draw.rectangle((width // 8, height // 4, width * 7 // 8, height * 3 // 4),
                           fill=SHOT_COLORS[shot])
            size = max(32, min(width, height) // 4)
            draw.rectangle((width - size, 0, width - 1, size - 1), fill=FRAME_COLORS[index])
            path = self.root / f'frame-{index:04d}.png'
            image.save(path, format='PNG')
            paths.append(path)
        return paths

    @staticmethod
    def nearest(rgb, colors):
        return min(range(len(colors)), key=lambda i: sum((rgb[c] - colors[i][c]) ** 2 for c in range(3)))

    def decoded_frames(self, movie, width, height):
        raw = self.tool('ffmpeg', '-xerror', '-err_detect', 'explode', '-i', movie,
                        '-map', '0:v:0', '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-')
        stride = width * height * 3
        self.assertEqual(len(raw) % stride, 0)
        return [raw[offset:offset + stride] for offset in range(0, len(raw), stride)]

    def pixel(self, frame, width, x, y):
        offset = (y * width + x) * 3
        return tuple(frame[offset:offset + 3])

    def exercise(self, rate, profile, size):
        width, height = size
        paths = self.make_sequence(width, height)
        source = video.build_source(self.root, paths,
                                    fps={'numerator': rate[0], 'denominator': rate[1]},
                                    origin='synthetic')
        request = video.make_request(source, profile=profile)
        ext = video.PROFILES[profile]['extension']
        output = self.root / f'{rate[0]}-{rate[1]}-{profile}{ext}'
        receipt = video.encode(request, self.root, output)
        self.assertTrue(receipt['verified'])
        self.assertTrue(video.verify_export(output, request, root=self.root)['verified'])

        probe = json.loads(self.tool('ffprobe', '-show_streams', '-show_format', '-count_frames',
                                     '-of', 'json', output))
        self.assertEqual(len(probe['streams']), 1)
        stream = probe['streams'][0]
        self.assertEqual(stream['codec_type'], 'video')
        self.assertEqual(stream['codec_name'], 'h264' if profile == 'h264-mp4' else 'vp9')
        self.assertEqual((stream['width'], stream['height']), size)
        self.assertEqual(Fraction(stream['avg_frame_rate']), Fraction(*rate))
        self.assertEqual(int(stream['nb_read_frames']), FRAME_COUNT)
        time_base = Fraction(stream['time_base'])
        frames_probe = json.loads(self.tool('ffprobe', '-select_streams', 'v:0', '-show_frames',
                                            '-show_entries', 'frame=best_effort_timestamp',
                                            '-of', 'json', output))['frames']
        timestamps = [int(frame['best_effort_timestamp']) * time_base for frame in frames_probe]
        period = Fraction(rate[1], rate[0])
        self.assertEqual(len(timestamps), FRAME_COUNT)
        for i, timestamp in enumerate(timestamps):
            self.assertLessEqual(abs(timestamp - i * period), time_base)
        expected_duration = FRAME_COUNT * period
        duration_text = probe['format']['duration']
        decimal_places = len(duration_text.partition('.')[2]) if '.' in duration_text else 0
        ffprobe_quantum = Fraction(1, 10 ** decimal_places)
        duration_tolerance = min(time_base * 2, period / 2) + ffprobe_quantum / 2
        self.assertLessEqual(abs(Fraction(duration_text) - expected_duration),
                             duration_tolerance)

        decoded = self.decoded_frames(output, width, height)
        self.assertEqual(len(decoded), FRAME_COUNT)
        for i, frame in enumerate(decoded):
            shot = i // 4
            center = self.pixel(frame, width, width // 2, height // 2)
            frame_patch = self.pixel(frame, width, width - max(32, min(width, height) // 8),
                                     max(16, min(width, height) // 8))
            self.assertLessEqual(self.nearest(center, SHOT_COLORS), shot)
            self.assertEqual(self.nearest(center, SHOT_COLORS), shot)
            self.assertEqual(self.nearest(frame_patch, FRAME_COLORS), i)
        # Explicitly assert the two cut boundaries on each side.
        shot_ids = [self.nearest(self.pixel(frame, width, width // 2, height // 2), SHOT_COLORS)
                    for frame in decoded]
        self.assertEqual(shot_ids[3:5], [0, 1])
        self.assertEqual(shot_ids[7:9], [1, 2])

    def test_fractional_three_shot_cuts_for_both_codecs(self):
        for rate in RATES:
            for profile in PROFILES:
                with self.subTest(rate=rate, profile=profile):
                    self.exercise(rate, profile, (320, 240))

    def test_high_resolution_fractional_three_shot_case(self):
        self.exercise((24000, 1001), 'h264-mp4', (1920, 1080))


if __name__ == '__main__':
    unittest.main()
