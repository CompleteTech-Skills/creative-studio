"""Small contract tests for the stylized ocean foam atlas."""
import math
import pathlib
import struct
import sys
import unittest
import zlib

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / 'scripts'))
from ocean_foam_atlas import build_foam_atlas
from ocean_wake import wake_height


def decode_png(data):
    """Decode the non-interlaced 8-bit grayscale/RGB/RGBA PNGs used by atlas."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise AssertionError('not a PNG')
    pos = 8
    chunks = []
    width = height = color_type = None
    while pos < len(data):
        length = struct.unpack('>I', data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b'IHDR':
            width, height, depth, color_type, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            if (depth, compression, filtering, interlace) != (8, 0, 0, 0):
                raise AssertionError('unsupported PNG encoding')
        elif kind == b'IDAT':
            chunks.append(payload)
        elif kind == b'IEND':
            break
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    stride = width * channels
    raw = zlib.decompress(b''.join(chunks))
    rows = []
    prior = bytearray(stride)
    offset = 0
    for _ in range(height):
        mode = raw[offset]
        offset += 1
        scan = bytearray(raw[offset:offset + stride])
        offset += stride
        for i in range(stride):
            left = scan[i - channels] if i >= channels else 0
            up = prior[i]
            upper_left = prior[i - channels] if i >= channels else 0
            if mode == 1:
                scan[i] = (scan[i] + left) & 255
            elif mode == 2:
                scan[i] = (scan[i] + up) & 255
            elif mode == 3:
                scan[i] = (scan[i] + ((left + up) // 2)) & 255
            elif mode == 4:
                p = left + up - upper_left
                pa, pb, pc = abs(p-left), abs(p-up), abs(p-upper_left)
                predictor = left if pa <= pb and pa <= pc else up if pb <= pc else upper_left
                scan[i] = (scan[i] + predictor) & 255
            elif mode != 0:
                raise AssertionError('unsupported PNG filter')
        rows.append(np.frombuffer(scan, dtype=np.uint8))
        prior = scan
    return np.stack(rows).reshape(height, width, channels)


class OceanFoamAtlasTests(unittest.TestCase):
    def setUp(self):
        self.bounds = (-100., 20., -50., 50.)
        self.resolution = (60, 50)
        self.samples = [dict(time=3., position=(0., 0.), heading=0., speed=5.)]

    def atlas(self, samples=None, **kwargs):
        return build_foam_atlas(self.bounds, self.resolution,
                                self.samples if samples is None else samples,
                                amplitude_threshold=0.01, amplitude_scale=1.0, **kwargs)

    @staticmethod
    def frame_pixels(result, frame_index=0):
        image = decode_png(result['png'])
        frame = result['frames'][frame_index]
        x, y, width, height = frame['rect']
        patch = image[y:y + height, x:x + width]
        # Alpha encodes coverage for RGBA, grayscale/RGB use their first channel.
        return patch[..., 3] if patch.shape[-1] == 4 else patch[..., 0]

    def test_png_frame_region_wedge_and_forward_direction(self):
        result = self.atlas()
        self.assertEqual(result['image_size'], (60, 50))
        self.assertEqual(len(result['frames']), 1)
        self.assertEqual(result['frames'][0]['time'], 3.)
        pixels = self.frame_pixels(result)
        self.assertGreater(int(pixels.max()), 0)
        self.assertEqual(int(pixels[:, 50:].max()), 0)  # x >= 0 is ahead of the stern
        # Pixel-center coordinates outside the Kelvin wedge are fully clear.
        xs = self.bounds[0] + (np.arange(self.resolution[0]) + .5) * (self.bounds[1] - self.bounds[0]) / self.resolution[0]
        zs = self.bounds[2] + (np.arange(self.resolution[1]) + .5) * (self.bounds[3] - self.bounds[2]) / self.resolution[1]
        xx, zz = np.meshgrid(xs, zs)
        outside = np.abs(zz) >= np.maximum(-xx, 0) * math.tan(math.asin(1 / 3))
        self.assertTrue(np.all(pixels[outside] == 0))

    def test_heading_rotation_and_stationary_track(self):
        original = self.frame_pixels(self.atlas())
        rotated_bounds = (-50., 50., -100., 20.)
        rotated = build_foam_atlas(rotated_bounds, (50, 60),
                                   [dict(time=3., position=(0., 0.), heading=math.pi / 2, speed=5.)],
                                   amplitude_threshold=0.01, amplitude_scale=1.0)
        np.testing.assert_array_equal(original.T[:, ::-1], self.frame_pixels(rotated))
        still = self.atlas([dict(time=3., position=(0., 0.), heading=0., speed=0.)])
        self.assertTrue(np.all(self.frame_pixels(still) == 0))

    def test_cells_match_independent_wake_samples(self):
        result = self.atlas()
        pixels = self.frame_pixels(result)
        xs = self.bounds[0] + (np.arange(self.resolution[0]) + .5) * (self.bounds[1] - self.bounds[0]) / self.resolution[0]
        zs = self.bounds[2] + (np.arange(self.resolution[1]) + .5) * (self.bounds[3] - self.bounds[2]) / self.resolution[1]
        xx, zz = np.meshgrid(xs, zs)
        field = wake_height(xx, zz, self.samples)
        # The atlas applies one documented threshold and scale; check exact
        # quantized coverage for clearly active points and exact clear pixels.
        expected = np.clip(np.abs(field) / 1.0, 0., 1.)
        expected[np.abs(field) < 0.01] = 0.
        expected = np.rint(expected * 255).astype(np.uint8)
        np.testing.assert_array_equal(pixels, expected)

    def test_stable_frame_order_and_time_map(self):
        samples = [dict(time=t, position=(0., 0.), heading=0., speed=5.) for t in (1., 2.)]
        result = build_foam_atlas(self.bounds, self.resolution, samples,
                                  amplitude_threshold=0.01, amplitude_scale=1.0)
        self.assertEqual([f['time'] for f in result['frames']], [1., 2.])
        self.assertEqual([f['rect'][0] for f in result['frames']], [0, self.resolution[0]])
        self.assertEqual(result['image_size'], (self.resolution[0] * 2, self.resolution[1]))

    def test_rejects_invalid_inputs_and_resource_overruns(self):
        invalid = [
            ((0., 0., -1., 1.), (4, 4), self.samples),
            ((-1e308, 1e308, -1., 1.), (4, 4), self.samples),
            ((0., 1., 0., 1.), (True, 4), self.samples),
            ((0., 1., 0., 1.), (0, 4), self.samples),
            ((0., 1., 0., 1.), (4, 4), [dict(time=0., position=(0., 0.), heading=0., speed=-1.)]),
            ((0., 1., 0., 1.), (4, 4), [dict(time=1., position=(0., 0.), heading=0., speed=1.), dict(time=1., position=(0., 0.), heading=0., speed=1.)]),
        ]
        for bounds, resolution, samples in invalid:
            with self.subTest(bounds=bounds, resolution=resolution, samples=samples):
                with self.assertRaises(ValueError):
                    build_foam_atlas(bounds, resolution, samples, amplitude_threshold=0.01, amplitude_scale=1.0)
        with self.assertRaises(ValueError):
            build_foam_atlas(self.bounds, (100000, 100000), self.samples,
                             amplitude_threshold=0.01, amplitude_scale=1.0)
        with self.assertRaises(ValueError):
            build_foam_atlas(self.bounds, self.resolution, self.samples,
                             amplitude_threshold=-1., amplitude_scale=1.0)


if __name__ == '__main__':
    unittest.main()
