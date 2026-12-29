"""Synthetic Blender frame inventory through the shared silent video exporter."""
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

from PIL import Image

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS.parent / 'scripts'))
import silent_video as video

MEDIA_AVAILABLE = bool(shutil.which('ffmpeg') and shutil.which('ffprobe') and video.secure_publication_supported())
if os.environ.get('HATCH_SILENT_MEDIA_TEST') == '1' and not MEDIA_AVAILABLE:
    raise RuntimeError('HATCH_SILENT_MEDIA_TEST requires real FFmpeg and ffprobe')

FPS = {'numerator': 24, 'denominator': 1}
COLORS = ((220, 35, 30), (25, 205, 45), (30, 55, 220))


@unittest.skipUnless(MEDIA_AVAILABLE, 'FFmpeg/ffprobe integration tools unavailable')
class Cinematics3DSilentDeliveryWorkflow(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='cinematics3d-silent-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        frames = []
        for index, color in enumerate(COLORS):
            name = f'frame-{index:04d}.png'
            path = self.root / name
            Image.new('RGB', (64, 48), color).save(path, format='PNG')
            data = path.read_bytes()
            frames.append({'index': index, 'path': name,
                           'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
        self.manifest = {'schema_version': 1, 'kind': 'blender-frame-manifest',
                         'engine': 'CYCLES', 'fps': FPS, 'frames': frames}

    def run_tool(self, name, *arguments):
        result = subprocess.run([shutil.which(name), '-v', 'error', *map(str, arguments)],
                                capture_output=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        return result.stdout

    def test_blender_inventory_exports_ordered_silent_mp4_and_webm(self):
        source = video.source_from_blender_manifest(self.root, self.manifest)
        self.assertEqual(source['fps'], FPS)
        self.assertEqual([frame['path'] for frame in source['frames']],
                         [frame['path'] for frame in self.manifest['frames']])
        for profile in ('h264-mp4', 'vp9-webm'):
            with self.subTest(profile=profile):
                request = video.make_request(source, profile)
                output = self.root / ('delivery' + video.PROFILES[profile]['extension'])
                receipt = video.encode(request, self.root, output)
                self.assertTrue(receipt['verified'])
                report = json.loads(self.run_tool('ffprobe', '-show_streams', '-show_frames',
                                                  '-select_streams', 'v:0', '-of', 'json', output))
                streams = json.loads(self.run_tool('ffprobe', '-show_streams', '-of', 'json', output))['streams']
                self.assertEqual([stream['codec_type'] for stream in streams], ['video'])
                self.assertEqual(len(report['frames']), len(COLORS))
                stream = report['streams'][0]
                self.assertEqual((stream['width'], stream['height']), (64, 48))
                self.assertEqual(stream['codec_name'], 'h264' if profile == 'h264-mp4' else 'vp9')
                self.assertEqual(stream['avg_frame_rate'], '24/1')
                time_base = Fraction(stream['time_base'])
                self.assertGreater(time_base, 0)
                timestamps = [int(frame['best_effort_timestamp']) * time_base
                              for frame in report['frames']]
                self.assertEqual(timestamps[0], 0)
                for previous, current in zip(timestamps, timestamps[1:]):
                    self.assertLessEqual(abs((current - previous) - Fraction(1, 24)), time_base)
                raw = self.run_tool('ffmpeg', '-i', output, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-')
                decoded = [raw[offset:offset + 64 * 48 * 3]
                           for offset in range(0, len(raw), 64 * 48 * 3)]
                self.assertEqual(len(decoded), len(COLORS))
                for frame, expected in zip(decoded, COLORS):
                    pixels = [frame[offset:offset + 3] for offset in range(0, len(frame), 3)]
                    actual = tuple(round(sum(pixel[channel] for pixel in pixels) / len(pixels))
                                   for channel in range(3))
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(actual, expected)), 35)

    def test_changed_frame_is_rejected_before_encode(self):
        source = video.source_from_blender_manifest(self.root, self.manifest)
        path = self.root / self.manifest['frames'][1]['path']
        Image.new('RGB', (64, 48), (0, 0, 0)).save(path, format='PNG')
        with self.assertRaisesRegex(ValueError, 'inventory differs from actual bytes/order'):
            video.source_from_blender_manifest(self.root, self.manifest)


if __name__ == '__main__':
    unittest.main()
