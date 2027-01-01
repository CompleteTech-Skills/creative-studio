"""Independent trilinear checks for the in-memory cinematic LUT adapter."""
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_lut import apply_lut


# Eight intentionally unrelated RGB values. File rows enumerate red fastest,
# then green, then blue; thus index = blue*4 + green*2 + red.
ROWS = (
    (0.03, 0.17, 0.29), (0.81, 0.12, 0.07),
    (0.22, 0.93, 0.14), (0.41, 0.26, 0.88),
    (0.72, 0.08, 0.64), (0.11, 0.57, 0.95),
    (0.98, 0.44, 0.21), (0.35, 0.79, 0.52),
)
CUBE = (
    b'LUT_3D_SIZE 2\nDOMAIN_MIN -1 2 10\nDOMAIN_MAX 3 6 18\n'
    + ''.join('%.17g %.17g %.17g\n' % row for row in ROWS).encode('ascii')
)
TOL = 2e-15


def make_effect(data=CUBE, strength=1.0):
    value = default_effect('lut', 'weighted-cube')
    value['operation']['parameters']['strength'] = strength
    value['inputs'] = [dict(id='weighted-cube', version='1.0.0', kind='lut-file',
                            path='looks/weighted.cube', sha256=hashlib.sha256(data).hexdigest())]
    return value


def invoke(effect, pixels, data=CUBE):
    return apply_lut(effect, pixels, data, input_encoding='linear-srgb', output_encoding='linear-srgb')


def trilinear(point):
    """Direct eight-corner weighted sum, separate from the production lookup."""
    low = (-1.0, 2.0, 10.0)
    high = (3.0, 6.0, 18.0)
    f = tuple((min(max(v, a), b) - a) / (b - a) for v, a, b in zip(point, low, high))
    out = [0.0, 0.0, 0.0]
    for blue in range(2):
        for green in range(2):
            for red in range(2):
                weight = ((f[0] if red else 1-f[0])
                          * (f[1] if green else 1-f[1])
                          * (f[2] if blue else 1-f[2]))
                color = ROWS[blue * 4 + green * 2 + red]
                for channel in range(3):
                    out[channel] += weight * color[channel]
    return np.array(out, dtype=np.float64)


class TrilinearWorkflowTests(unittest.TestCase):
    def test_nonsymmetric_interior_matches_independent_eight_weight_sum(self):
        point = np.array([0.2, 3.1, 14.8], dtype=np.float64)
        actual = invoke(make_effect(), point.reshape(1, 3))[0]
        np.testing.assert_allclose(actual, trilinear(point), rtol=0, atol=TOL)

    def test_all_lattice_corners_and_out_of_domain_clamping(self):
        points = []
        expected = []
        for blue in range(2):
            for green in range(2):
                for red in range(2):
                    points.append((-1 + 4*red, 2 + 4*green, 10 + 8*blue))
                    expected.append(ROWS[blue*4 + green*2 + red])
        points.extend(((-9, 3.2, 15), (2.1, 8, 16), (0.7, 4.4, 30)))
        expected.extend((trilinear((-1, 3.2, 15)), trilinear((2.1, 6, 16)),
                         trilinear((0.7, 4.4, 18))))
        actual = invoke(make_effect(), np.asarray(points, dtype=np.float64))
        np.testing.assert_allclose(actual, np.asarray(expected), rtol=0, atol=TOL)

    def test_fractional_strength_rgba_noncontiguous_view_and_immutability(self):
        backing = np.array([[0.2, 3.1, 14.8, 0.375, 99.0],
                            [2.2, 5.5, 11.0, 0.625, 88.0]], dtype=np.float64)
        pixels = backing[:, :4]
        self.assertFalse(pixels.flags.c_contiguous)
        before = pixels.copy()
        strength = 0.375
        result = invoke(make_effect(strength=strength), pixels)
        transformed = np.stack([trilinear(row[:3]) for row in before])
        expected = before.copy()
        expected[:, :3] = (1-strength)*before[:, :3] + strength*transformed
        np.testing.assert_allclose(result, expected, rtol=0, atol=TOL)
        np.testing.assert_array_equal(pixels, before)
        self.assertFalse(np.shares_memory(result, pixels))

    def test_effect_reference_is_hash_of_exact_cube_bytes(self):
        self.assertEqual(make_effect()['inputs'][0]['sha256'], hashlib.sha256(CUBE).hexdigest())
        result = invoke(make_effect(), np.array([[0.2, 3.1, 14.8]], dtype=np.float64))
        np.testing.assert_allclose(result[0], trilinear((0.2, 3.1, 14.8)), rtol=0, atol=TOL)


if __name__ == '__main__':
    unittest.main()
