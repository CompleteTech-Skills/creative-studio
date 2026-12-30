"""Tests for the deliberately narrow, fixed-topology USDA cache."""
from ctypes import c_float
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_point_cache import encode_cache, decode_cache, frame_hash


TIMED_CACHE = b'''#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
    timeCodesPerSecond = 37.5
)

def Mesh "Cache"
{
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    uniform token subdivisionScheme = "none"
    point3f[] points.timeSamples = {
        9.375: [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        28.125: [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.5)],
    }
}
'''
RATE_LINE = b'    timeCodesPerSecond = 37.5\n'
LEGACY_CACHE = TIMED_CACHE.replace(RATE_LINE, b'')


class PointCacheTimingTests(unittest.TestCase):
    def setUp(self):
        self.triangles = [(0, 1, 2)]
        self.samples = [
            (9.375, [(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
            (28.125, [(0, 0, 0), (1, 0, 0), (0, 1, 0.5)]),
        ]
        self.identities = {
            9.375: hashlib.sha256(b'(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)').hexdigest(),
            28.125: hashlib.sha256(b'(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.5)').hexdigest(),
        }

    def test_authored_rate_preserves_deformation_playback_seconds(self):
        self.assertEqual(encode_cache(self.triangles, self.samples, time_codes_per_second=37.5),
                         TIMED_CACHE)
        text = TIMED_CACHE.decode('ascii')
        rate, = re.findall(r'^    timeCodesPerSecond = (\S+)$', text, re.M)
        labels = re.findall(r'^        (\S+): \[', text, re.M)
        self.assertEqual([Fraction(label) / Fraction(rate) for label in labels],
                         [Fraction(1, 4), Fraction(3, 4)])
        self.assertEqual(decode_cache(TIMED_CACHE, self.triangles, self.identities,
                                      expected_time_codes_per_second=37.5),
                         (self.triangles, self.samples))

    def test_legacy_bytes_and_explicit_default_rate(self):
        self.assertEqual(encode_cache(self.triangles, self.samples), LEGACY_CACHE)
        self.assertEqual(decode_cache(LEGACY_CACHE, self.triangles, self.identities),
                         (self.triangles, self.samples))
        explicit_default = TIMED_CACHE.replace(RATE_LINE, b'    timeCodesPerSecond = 24.0\n')
        self.assertEqual(encode_cache(self.triangles, self.samples, time_codes_per_second=24),
                         explicit_default)
        self.assertEqual(decode_cache(explicit_default, self.triangles, self.identities),
                         (self.triangles, self.samples))

    def test_rate_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            decode_cache(TIMED_CACHE, self.triangles, self.identities)
        explicit_default = TIMED_CACHE.replace(RATE_LINE, b'    timeCodesPerSecond = 24.0\n')
        for data, expected in ((LEGACY_CACHE, 37.5), (explicit_default, 37.5),
                               (TIMED_CACHE, math.nextafter(37.5, math.inf))):
            with self.subTest(data=data, expected=expected), self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities,
                             expected_time_codes_per_second=expected)

    def test_invalid_requested_rates_rejected(self):
        for rate in (False, True, '37.5', 0, -0.0, -37.5, float('nan'), float('inf'),
                     -float('inf'), 2**53 + 1, 10**400):
            with self.subTest(writer_rate=rate), self.assertRaises(ValueError):
                encode_cache(self.triangles, self.samples, time_codes_per_second=rate)
            with self.subTest(expected_rate=rate), self.assertRaises(ValueError):
                decode_cache(TIMED_CACHE, self.triangles, self.identities,
                             expected_time_codes_per_second=rate)
        with self.assertRaises(ValueError):
            decode_cache(LEGACY_CACHE, self.triangles, self.identities,
                         expected_time_codes_per_second=None)

    def test_canonical_scientific_rate_and_exact_integer_rate(self):
        for rate, token in ((5e-324, b'5e-324'), (2**53 + 2, b'9007199254740994.0')):
            with self.subTest(rate=rate):
                expected = TIMED_CACHE.replace(RATE_LINE, b'    timeCodesPerSecond = ' + token + b'\n')
                self.assertEqual(encode_cache(self.triangles, self.samples, time_codes_per_second=rate),
                                 expected)
                self.assertEqual(decode_cache(expected, self.triangles, self.identities,
                                              expected_time_codes_per_second=rate),
                                 (self.triangles, self.samples))

    def test_malformed_rate_metadata_rejected(self):
        for token, expected in ((b'37.50', 37.5), (b'3.75e1', 37.5), (b'"37.5"', 37.5),
                                (b'37.5 # extra', 37.5), (b'nan', 37.5), (b'inf', 37.5),
                                (b'1e+999', 37.5), (b'0.0', 37.5), (b'-37.5', 37.5),
                                (b'9007199254740993.0', 2**53), (b'24', 24.0)):
            data = TIMED_CACHE.replace(RATE_LINE, b'    timeCodesPerSecond = ' + token + b'\n')
            with self.subTest(token=token), self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities,
                             expected_time_codes_per_second=expected)

    def test_duplicate_rate_metadata_rejected(self):
        for second_rate in (RATE_LINE, b'    timeCodesPerSecond = 24.0\n'):
            data = TIMED_CACHE.replace(RATE_LINE, RATE_LINE + second_rate)
            with self.subTest(second_rate=second_rate), self.assertRaises(ValueError):
                decode_cache(data, self.triangles, self.identities,
                             expected_time_codes_per_second=37.5)

    def test_timed_cache_verifies_original_ordered_point_hashes(self):
        for time, points in self.samples:
            self.assertEqual(frame_hash(points), self.identities[time])
        reordered = TIMED_CACHE.replace(b'(1.0, 0.0, 0.0), (0.0, 1.0, 0.5)',
                                       b'(0.0, 1.0, 0.5), (1.0, 0.0, 0.0)')
        with self.assertRaisesRegex(ValueError, 'Frame identity mismatch'):
            decode_cache(reordered, self.triangles, self.identities,
                         expected_time_codes_per_second=37.5)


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
