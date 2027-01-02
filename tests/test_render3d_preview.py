"""Render3D display previews use verified decoded pixels; fixtures are synthetic."""
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_contracts import Render3DError
from render3d_preview import preview

try:
    import numpy as np
    import OpenEXR
    from PIL import Image
    DEPENDENCIES = True
except ImportError:
    DEPENDENCIES = False


def chunk(kind, data):
    payload = kind + data
    return struct.pack('>I', len(data)) + payload + struct.pack('>I', zlib.crc32(payload) & 0xffffffff)


def rgba_png(rows):
    """Build a real, noninterlaced RGBA PNG with filter-zero rows."""
    height, width = len(rows), len(rows[0])
    raw = b''.join(b'\0' + bytes(channel for pixel in row for channel in pixel) for row in rows)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def request(pass_name='combined', *, exr=False):
    is_exr = exr or pass_name != 'combined'
    passes = ['combined'] if pass_name == 'combined' else ['combined', pass_name]
    return dict(schema_version=1, kind='render3d-request', id='preview-test',
        project=dict(id='project', version='1.0.0'), scene=dict(id='scene', version='1.0.0'),
        shot=dict(id='shot', version='1.0.0'), mode='3d',
        snapshot=dict(path='snapshot.json', bytes=7, sha256='0' * 64),
        fps=dict(numerator=24, denominator=1), frame_range=dict(start=0, end=1),
        source_start=dict(numerator=0, denominator=1), playback_rate=dict(numerator=1, denominator=1),
        camera='camera', settings=dict(engine='cycles', device_policy='cpu', device=None,
            allow_cpu_fallback=False, resolution=[2, 2], samples=1, seed=0, denoise=False,
            output=dict(format='exr' if is_exr else 'png', bit_depth=32 if is_exr else 8,
                passes=passes, alpha='straight', color_space='linear' if is_exr else 'srgb'),
            exposure=0, view_transform='standard', resources=dict(memory_bytes=1024**2,
            storage_bytes=1024**2, timeout_seconds=30, workers=1, max_frames=1)),
        priority=0, max_attempts=1, cache_policy='refresh',
        destination=dict(path='render', owner_token='test-owner'))


@unittest.skipUnless(DEPENDENCIES, 'optional PNG preview packages unavailable')
class Render3DPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Distinct corners catch vertical flips and channel swaps. Alpha zero is preserved.
        self.source = self.root / 'source.png'
        self.source.write_bytes(rgba_png([
            [(255, 0, 0, 255), (0, 255, 0, 128)],
            [(0, 0, 255, 0), (255, 255, 255, 255)],
        ]))
        self.destination = self.root / 'preview.png'

    def tearDown(self):
        self.temp.cleanup()

    def test_decoder_budgets_are_capped_by_request_resources(self):
        value = request()
        value['settings']['resources']['storage_bytes'] = 4096
        value['settings']['resources']['memory_bytes'] = 2048
        decoded = dict(format='png', sha256='0' * 64)
        pixels = {'R': np.zeros((2, 2)), 'G': np.zeros((2, 2)), 'B': np.zeros((2, 2)),
                  'A': np.ones((2, 2))}
        with patch('render3d_verify.decode_image', return_value=(decoded, pixels)) as decode:
            preview(value, self.source, self.destination, pass_name='combined')
        self.assertEqual(decode.call_args.kwargs['max_bytes'], 4096)
        self.assertEqual(decode.call_args.kwargs['memory_bytes'], 2048)

    def test_decodes_orientation_and_preserves_transparent_pixel(self):
        report = preview(request(), self.source, self.destination, pass_name='combined')
        with Image.open(self.destination) as image:
            self.assertEqual(image.mode, 'RGBA')
            pixels = np.asarray(image)
        self.assertEqual(pixels[0, 0].tolist(), [255, 0, 0, 255])
        self.assertEqual(pixels[0, 1].tolist(), [0, 255, 0, 128])
        self.assertEqual(pixels[1, 0].tolist(), [0, 0, 255, 0])
        self.assertEqual(pixels[1, 1].tolist(), [255, 255, 255, 255])
        self.assertEqual(report['source_sha256'], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(report['pass'], 'combined')

    def write_exr(self, channels):
        path = self.root / 'source.exr'
        OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'dataWindow': ((0, 0), (1, 1))}, channels).write(str(path))
        return path

    def test_linear_color_maps_to_srgb(self):
        half = np.full((2, 2), 0.5, dtype=np.float32)
        one = np.ones((2, 2), dtype=np.float32)
        source = self.write_exr({'R': half, 'G': half, 'B': half, 'A': one})
        report = preview(request(exr=True), source, self.destination, pass_name='combined')
        with Image.open(self.destination) as image:
            self.assertEqual(np.asarray(image)[0, 0].tolist(), [188, 188, 188, 255])
        self.assertEqual(report['mapping'], 'linear-to-srgb')

    def test_normal_and_depth_have_explicit_display_mappings(self):
        normal = self.write_exr({'X': np.array([[-1, 1], [0, 0]], dtype=np.float32),
                                 'Y': np.zeros((2, 2), dtype=np.float32),
                                 'Z': np.zeros((2, 2), dtype=np.float32)})
        preview(request('normal'), normal, self.destination, pass_name='normal')
        with Image.open(self.destination) as image:
            pixels = np.asarray(image)
        self.assertEqual(pixels[0, 0].tolist(), [0, 128, 128])
        self.assertEqual(pixels[0, 1].tolist(), [255, 128, 128])
        depth = self.write_exr({'Z': np.array([[0, 5], [10, 15]], dtype=np.float32)})
        destination = self.root / 'depth.png'
        report = preview(request('depth'), depth, destination, pass_name='depth', depth_range=(5, 10))
        with Image.open(destination) as image:
            pixels = np.asarray(image)
        self.assertEqual(pixels.tolist(), [[0, 0], [255, 255]])
        self.assertEqual(report['depth_range'], [5.0, 10.0])

    def test_destination_must_be_fresh(self):
        self.destination.write_bytes(b'keep me')
        with self.assertRaises(Render3DError):
            preview(request(), self.source, self.destination, pass_name='combined')
        self.assertEqual(self.destination.read_bytes(), b'keep me')

    def test_corrupt_input_rejects_without_publishing(self):
        self.source.write_bytes(b'not a png')
        with self.assertRaises(Render3DError):
            preview(request(), self.source, self.destination, pass_name='combined')
        self.assertFalse(self.destination.exists())

    def test_depth_ranges_must_be_finite_and_increasing(self):
        for depth_range in ((0, 0), (2, 1), (-1, 2), (1, float('inf'))):
            with self.subTest(depth_range=depth_range), self.assertRaises(Render3DError):
                preview(request('depth'), self.source, self.destination,
                        pass_name='depth', depth_range=depth_range)
        self.assertFalse(self.destination.exists())

    def test_request_requires_explicit_selected_pass(self):
        with self.assertRaises(Render3DError):
            preview(request(), self.source, self.destination, pass_name='depth')
        self.assertFalse(self.destination.exists())


if __name__ == '__main__':
    unittest.main()
