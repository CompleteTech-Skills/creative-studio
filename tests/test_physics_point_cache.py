"""Tests for the deliberately narrow, fixed-topology USDA cache."""
from ctypes import c_float
import hashlib
import math
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_point_cache import encode_cache, decode_cache, frame_hash


class PointCacheTests(unittest.TestCase):
    def setUp(self):
        self.triangles = [(0, 1, 2), (1, 3, 2)]
        self.samples = [(i / 2, [(x, y, 0.1 * math.sin(i / 3 + x + y))
                                   for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]])
                        for i in range(24)]
        self.identities = {time: frame_hash(points) for time, points in self.samples}

    def test_wave_roundtrip_and_independent_authored_fields(self):
        data = encode_cache(self.triangles, self.samples)
        self.assertEqual(data, encode_cache(self.triangles, self.samples))
        text = data.decode('ascii')
        self.assertEqual(re.findall(r'^        ([0-9.]+): \[', text, re.M),
                         [str(float(t)) for t, _ in self.samples])
        self.assertIn('    uniform token subdivisionScheme = "none"', text.splitlines())
        self.assertIn('int[] faceVertexCounts = [3, 3]', text)
        self.assertIn('int[] faceVertexIndices = [0, 1, 2, 1, 3, 2]', text)
        triangles, samples = decode_cache(data, self.triangles, self.identities)
        self.assertEqual(triangles, self.triangles)
        for (time, points), (actual_time, actual) in zip(self.samples, samples):
            self.assertEqual(time, actual_time)
            for point, result in zip(points, actual):
                for expected, got in zip(point, result):
                    self.assertLessEqual(abs(expected - got), 1e-5)

    def test_point3f_rounding_and_underflow_before_writing_and_hashing(self):
        points = [(100000001.0, 1e-50, -1e-50), (0.1, -0.3, 2**-149),
                  (1, 0, 0), (0, 1, 0)]
        expected = [tuple(c_float(v).value for v in point) for point in points]
        payload = ', '.join(map(str, expected)).encode('ascii')
        digest = hashlib.sha256(payload).hexdigest()
        time = 100000001.0
        data = encode_cache(self.triangles, [(time, points)])
        self.assertIn(b'100000001.0: [' + payload + b']', data)
        self.assertEqual(frame_hash(points), digest)
        _, samples = decode_cache(data, self.triangles, {time: digest})
        self.assertEqual(samples, [(time, expected)])

    def test_rejects_noncanonical_point3f_even_with_matching_hash(self):
        points = [(100000000.0, 0.0, 0.0)] * 4
        data = encode_cache(self.triangles, [(0, points)])
        for value in (100000001.0, 1e-50):
            altered = [(value, 0.0, 0.0)] + points[1:]
            raw = ', '.join(map(str, altered)).encode('ascii')
            modified = data.replace(b'100000000.0', str(value).encode('ascii'), 1)
            for digest in (hashlib.sha256(raw).hexdigest(), frame_hash(altered)):
                with self.subTest(value=value, digest=digest), self.assertRaises(ValueError):
                    decode_cache(modified, self.triangles, {0: digest})

    def test_requires_polygonal_mesh(self):
        data = encode_cache(self.triangles, self.samples)
        scheme = b'    uniform token subdivisionScheme = "none"\n'
        for replacement in (b'', scheme.replace(b'none', b'catmullClark')):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                decode_cache(data.replace(scheme, replacement), self.triangles, self.identities)

    def test_integer_time_codes_must_be_exactly_representable(self):
        points = self.samples[0][1]
        digest = frame_hash(points)
        for time in (2**53 + 1, -(2**53 + 1)):
            with self.subTest(writer_time=time):
                with self.assertRaises(ValueError):
                    encode_cache(self.triangles, [(time, points)])
            with self.subTest(identity_time=time):
                data = encode_cache(self.triangles, [(float(time), points)])
                with self.assertRaises(ValueError):
                    decode_cache(data, self.triangles, {time: digest})
        for time in (2**53, -(2**53), 2**53 + 2):
            with self.subTest(exact_time=time):
                data = encode_cache(self.triangles, [(time, points)])
                _, samples = decode_cache(data, self.triangles, {time: digest})
                self.assertEqual(samples[0][0], time)

    def test_rejects_rounded_time_labels_with_original_identities(self):
        points = self.samples[0][1]
        for sign in (1, -1):
            time = sign * 2**53
            data = encode_cache(self.triangles, [(time, points)])
            altered = data.replace(f'{time}.0:'.encode('ascii'), f'{time + sign}:'.encode('ascii'))
            with self.subTest(time=time), self.assertRaises(ValueError):
                decode_cache(altered, self.triangles, {time: frame_hash(points)})

    def test_rejects_rounded_coordinate_with_original_hash(self):
        data = encode_cache(self.triangles, self.samples)
        altered = data.replace(b'(0.0,', b'(1e-400,', 1)
        with self.assertRaises(ValueError):
            decode_cache(altered, self.triangles, self.identities)

    def test_non_lf_boundaries_rejected_before_line_parsing(self):
        with patch('physics_point_cache.MAX_BYTES', 4096), patch('physics_point_cache.MAX_FRAMES', 1):
            for separator in (b'\r', b'\v', b'\f', b'\x1c', b'\x1d', b'\x1e'):
                with self.subTest(separator=separator), self.assertRaisesRegex(ValueError, 'line separator'):
                    decode_cache(separator * 4096, self.triangles, {0: self.identities[0]})

    def test_tampering_and_missing_duplicate_samples(self):
        data = encode_cache(self.triangles, self.samples)
        lines = data.splitlines(keepends=True)
        sample_lines = [i for i, line in enumerate(lines) if re.match(rb'        [0-9.]+: \[', line)]
        variants = [data.replace(b'(0.0, 0.0, 0.0)', b'(0.0, 0.0, 0.1)', 1),
                    data.replace(b'[0, 1, 2, 1, 3, 2]', b'[0, 2, 1, 1, 3, 2]', 1),
                    b''.join(lines[:sample_lines[0]] + lines[sample_lines[0]+1:]),
                    b''.join(lines[:sample_lines[1]] + [lines[sample_lines[0]]] + lines[sample_lines[1]:]),
                    data.replace(b')],\n', b'), ],\n', 1),
                    data.replace(b'int[] faceVertexCounts', b'int[] faceVertexCounts.timeSamples', 1)]
        for variant in variants:
            with self.subTest(variant=variant[:120]), self.assertRaises(ValueError):
                decode_cache(variant, self.triangles, self.identities)

    def test_invalid_input_and_bounds(self):
        bad = [([], self.samples), ([(0, 1, 9)], self.samples),
               ([(0, 0, 1)], self.samples),
               (self.triangles, self.samples + [self.samples[-1]]),
               (self.triangles, [(0, [(float('nan'), 0, 0)] * 4)]),
               (self.triangles, [(0, [(0, 0, 0)] * 4), (1, [(0, 0, 0)] * 3)])]
        for triangles, samples in bad:
            with self.subTest(triangles=triangles), self.assertRaises(ValueError):
                encode_cache(triangles, samples)
        data = encode_cache(self.triangles, self.samples)
        with patch('physics_point_cache.MAX_BYTES', 50):
            with self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples)
            with self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities)
        with patch('physics_point_cache.MAX_VERTICES', 3):
            with self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples)
            with self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities)
        with patch('physics_point_cache.MAX_TRIANGLES', 1):
            with self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples)
            with self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities)
        with patch('physics_point_cache.MAX_TOTAL_POINTS', 10):
            with self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples)
            with self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities)
        with patch('physics_point_cache.MAX_FRAMES', 2):
            with self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples)
            with self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities)


if __name__ == '__main__':
    unittest.main()
