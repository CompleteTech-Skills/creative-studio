"""Synthetic checks for the CPU-vs-GPU render comparison policy.

Images are generated here. Passing does not establish that any Blender device
rendered them, or that a real CPU and GPU pair meets the same limits.
"""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from render3d_contracts import Render3DError
from render3d_determinism import allows_bounded, compare_renders, image_metrics, provenance

CPU = provenance('cpu', '4.5.3 LTS')
OPTIX = provenance('optix', '4.5.3 LTS', '580.95.05')
SIZE = 256


def sphere(*, flip=False, shift=0):
    """A lit sphere on a transparent film, 100 pixels in radius."""
    y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
    x = (x - shift) / 100
    y = y / 100
    inside = x * x + y * y <= 1
    normal = np.stack([x, y, np.sqrt(np.clip(1 - x * x - y * y, 0, 1))], -1) * (-1 if flip else 1)
    light = np.clip(normal @ np.array([-0.4, -0.5, 0.768]), 0, 1) * 0.9 + 0.05
    pixels = np.zeros((SIZE, SIZE, 4), np.uint8)
    pixels[..., :3] = np.rint(light[..., None] * [220, 140, 60])
    pixels[..., 3] = 255
    pixels[~inside] = 0
    return pixels


def rounded(pixels):
    """Change 12 visible pixels by at most 5/255."""
    result = pixels.copy()
    result[120, 100:112, :3] += np.uint8(5)
    return result


class DeterminismTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.baseline = sphere()

    def write(self, name, pixels, **options):
        path = self.root / name
        Image.fromarray(pixels).save(path, 'PNG', **options)
        return path

    def compare(self, candidate, policy='bounded-perceptual', first=CPU, second=OPTIX, baseline=None):
        return compare_renders(self.write('a.png', self.baseline if baseline is None else baseline),
                               self.write('b.png', candidate), baseline_provenance=first,
                               candidate_provenance=second, policy=policy)

    def rejects(self, category, call, *args, **options):
        with self.assertRaises(Render3DError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.report['category'], category)

    def test_twelve_pixel_rounding_fails_exact_hash_but_passes_bounded(self):
        candidate = rounded(self.baseline)
        exact = self.compare(candidate, 'exact-hash')
        self.assertEqual((exact['admitted'], exact['failures'], exact['metrics']), (False, ['sha256'], None))
        for first, second in ((CPU, OPTIX), (OPTIX, CPU)):
            report = self.compare(candidate, first=first, second=second)
            self.assertTrue(report['admitted'], report)
            self.assertNotEqual(report['baseline']['sha256'], report['candidate']['sha256'])
        metrics = report['metrics']
        self.assertLess(metrics['rmse_rgba'], 0.001)
        self.assertAlmostEqual(metrics['max_abs'], 5 / 255)
        self.assertEqual(metrics['changed_pixel_fraction'], 12 / SIZE**2)
        self.assertEqual(metrics['silhouette_iou'], 1.0)
        self.assertIs(metrics['silhouette_visible'], True)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_visible_regressions_reject(self):
        missing_shader = self.baseline.copy()
        missing_shader[missing_shader[..., 3] > 0] = [255, 0, 255, 255]
        tinted = self.baseline.copy()
        tinted[..., 0] //= 2
        cases = dict(missing_shader=missing_shader, tinted=tinted,
                     flipped_normals=sphere(flip=True), empty=np.zeros_like(self.baseline))
        for name, candidate in cases.items():
            with self.subTest(name):
                report = self.compare(candidate)
                self.assertFalse(report['admitted'])
                self.assertIn('rmse_rgba', report['failures'])
        report = self.compare(sphere(shift=3))
        self.assertFalse(report['admitted'])
        self.assertIn('silhouette_iou', report['failures'])

    def test_each_limit_rejects_on_its_own(self):
        flat = np.full((64, 64, 4), 128, np.uint8)
        flat[..., 3] = 255
        noisy = flat.copy()
        noisy[::2, ::2, :3] += np.uint8(2)
        self.assertEqual(self.compare(noisy, baseline=flat)['failures'], ['global_ssim'])

        faint = np.zeros((64, 64, 4), np.uint8)
        faint[:32, :32, 3] = 255
        faint[:32, 32, 3] = 126
        edge = faint.copy()
        edge[:32, 32, 3] = 129
        self.assertEqual(self.compare(edge, baseline=faint)['failures'], ['silhouette_iou'])

        # Red and green trade places at equal luma, leaving SSIM and outline intact.
        red, green = flat.copy(), flat.copy()
        red[..., :3], green[..., :3] = [161, 100, 128], [128, 110, 128]
        self.assertEqual(self.compare(green, baseline=red)['failures'], ['rmse_rgba'])

    def test_rmse_limit_is_near_its_documented_value(self):
        visible = self.baseline[..., 3] > 0
        for step, failures in ((2, []), (3, ['rmse_rgba'])):
            with self.subTest(step):
                candidate = self.baseline.copy()
                candidate[visible, :3] += np.uint8(step)
                self.assertEqual(self.compare(candidate)['failures'], failures)

    def test_only_cpu_versus_gpu_from_one_blender_may_be_bounded(self):
        for backend in ('cuda', 'optix', 'metal'):
            self.assertTrue(allows_bounded(CPU, provenance(backend, '4.5.3 LTS', '1.0')))
        exact_only = [(CPU, CPU), (OPTIX, OPTIX),
                      (OPTIX, provenance('optix', '4.5.3 LTS', '581.0')),
                      (OPTIX, provenance('cuda', '4.5.3 LTS', '580.95.05')),
                      (CPU, provenance('optix', '5.0.0', '580.95.05'))]
        for first, second in exact_only:
            with self.subTest(first=first, second=second):
                self.assertFalse(allows_bounded(first, second))
                self.rejects('invalid-input', self.compare, self.baseline, first=first, second=second)
                self.assertTrue(self.compare(self.baseline, 'exact-hash', first, second)['admitted'])
                self.assertFalse(self.compare(rounded(self.baseline), 'exact-hash', first, second)['admitted'])
        self.rejects('invalid-input', self.compare, self.baseline, 'automatic')

    def test_exact_hash_covers_file_bytes_not_only_pixels(self):
        first = self.write('a.png', self.baseline, compress_level=1)
        second = self.write('b.png', self.baseline, compress_level=9)
        options = dict(baseline_provenance=CPU, candidate_provenance=CPU, policy='exact-hash')
        self.assertFalse(compare_renders(first, second, **options)['admitted'])
        self.assertTrue(compare_renders(first, first, **options)['admitted'])

    def test_provenance_tags_are_complete(self):
        self.rejects('unsupported-device', provenance, 'opencl', '4.5.3')
        self.rejects('invalid-input', provenance, 'optix', '4.5.3')
        self.rejects('invalid-input', provenance, 'cpu', '4.5.3', '580.95.05')
        for version in (None, '', 4.5, 'path/to/blender', '4.5.3\n', 'unknown'):
            self.rejects('invalid-input', provenance, 'cpu', version)
        self.rejects('invalid-input', provenance, 'optix', '4.5.3', 'unknown')
        for tags in (None, {}, dict(CPU, extra=1)):
            self.rejects('invalid-input', self.compare, self.baseline, first=tags)

    def test_hidden_color_is_ignored_and_opaque_outline_is_flagged(self):
        hidden = self.baseline.copy()
        hidden[hidden[..., 3] == 0] = [255, 255, 255, 0]
        self.assertEqual(image_metrics(self.baseline, hidden)['changed_pixel_fraction'], 0.0)
        opaque = self.baseline.copy()
        opaque[..., 3] = 255
        metrics = image_metrics(opaque, opaque)
        self.assertEqual((metrics['silhouette_iou'], metrics['silhouette_visible']), (1.0, False))
        self.assertAlmostEqual(metrics['global_ssim'], 1.0)

    def test_unusable_images_reject(self):
        good = self.write('good.png', self.baseline)
        payload = good.read_bytes()
        deep = io.BytesIO()
        Image.fromarray(np.zeros((8, 8), np.uint16)).save(deep, 'PNG')
        header = struct.pack('>IIBBBBB', 100000, 100000, 8, 6, 0, 0, 0)
        huge = (payload[:8] + struct.pack('>I', 13) + b'IHDR' + header
                + struct.pack('>I', zlib.crc32(b'IHDR' + header)) + payload[33:])
        cases = dict(text=(b'not a png' * 9, 'corrupt-output'), truncated=(payload[:-600], 'corrupt-output'),
                     deep=(deep.getvalue(), 'unsupported-feature'), huge=(huge, 'invalid-input'))
        options = dict(baseline_provenance=CPU, candidate_provenance=OPTIX, policy='bounded-perceptual')
        for name, (data, category) in cases.items():
            with self.subTest(name):
                path = self.root / (name + '.png')
                path.write_bytes(data)
                self.rejects(category, compare_renders, good, path, **options)
        self.rejects('missing-asset', compare_renders, good, self.root / 'absent.png', **options)
        self.rejects('invalid-input', self.compare, self.baseline[:100])


if __name__ == '__main__':
    unittest.main()
