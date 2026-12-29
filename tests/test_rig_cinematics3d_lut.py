"""In-memory cinematic LUT integration; no backend or rendering claims."""
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_lut import apply_lut, MAX_PIXELS
from rig_errors import RigError

# Red changes fastest. The mapping is (blue, red, green), in domain [0,2].
CUBE = (b'LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n'
        b'0 0 0\n0 1 0\n0 0 1\n0 1 1\n'
        b'1 0 0\n1 1 0\n1 0 1\n1 1 1\n')


def effect(data=CUBE, strength=1):
    value = default_effect('lut', 'look')
    value['operation']['parameters']['strength'] = strength
    value['inputs'] = [dict(id='look', version='1.0.0', kind='lut-file',
                            path='looks/look.cube', sha256=hashlib.sha256(data).hexdigest())]
    return value


def apply(value, pixels, data=CUBE, **kwargs):
    return apply_lut(value, pixels, data, input_encoding=kwargs.get('input_encoding', 'linear-srgb'),
                     output_encoding=kwargs.get('output_encoding', 'linear-srgb'))


class LutTests(unittest.TestCase):
    def test_strength_domain_alpha_and_original(self):
        for dtype in (np.float32, np.float64):
            pixels = np.array([[[.4, 1.0, 1.6, .25], [3, -1, 1, 0]]], dtype=dtype)
            before = pixels.copy()
            transformed = np.array([[[.8, .2, .5, .25], [.5, 1, 0, 0]]], dtype=dtype)
            for strength in (0, .5, 1):
                result = apply(effect(strength=strength), pixels)
                expected = before.copy()
                expected[..., :3] = (1-strength)*before[..., :3] + strength*transformed[..., :3]
                np.testing.assert_allclose(result, expected, atol=1e-7)
                np.testing.assert_array_equal(pixels, before)
                self.assertFalse(np.shares_memory(result, pixels))
                self.assertEqual(result.dtype, dtype)

    def test_disabled_is_validated_bypass(self):
        value = effect(); value['enabled'] = False
        pixels = np.array([[.2, .4, .6]], dtype=np.float64)
        np.testing.assert_array_equal(apply(value, pixels), pixels)
        with self.assertRaises(RigError): apply(value, pixels, CUBE + b'\n')

    def test_reference_and_invalid_table(self):
        pixels = np.zeros((1, 3), dtype=np.float32)
        with self.assertRaises(RigError): apply(effect(), pixels, CUBE + b'# different\n')
        for data in (b'LUT_1D_SIZE 2\n0 0 0\n', b'LUT_3D_SIZE 2\n0 0 0\n', b''):
            with self.subTest(data=data), self.assertRaises(RigError): apply(effect(data), pixels, data)
        bad = effect(); bad['inputs'][0]['kind'] = 'other'
        with self.assertRaises(RigError): apply(bad, pixels)
        bad = default_effect('exposure', 'wrong')
        with self.assertRaises(RigError): apply(bad, pixels)
        bad = effect(strength=2)
        with self.assertRaises(RigError): apply(bad, pixels)

    def test_encoding_must_be_explicit_and_compatible(self):
        pixels = np.zeros((1, 3), dtype=np.float64)
        with self.assertRaises(TypeError): apply_lut(effect(), pixels, CUBE)
        for key in ('input_encoding', 'output_encoding'):
            for encoding in ('srgb', 'log2-srgb', None, ['linear-srgb']):
                with self.subTest(key=key, encoding=encoding), self.assertRaises(RigError):
                    apply(effect(), pixels, **{key: encoding})

    def test_bad_pixels_and_budget(self):
        for pixels in (np.zeros((1, 3), dtype=np.int32), np.zeros((2, 2)),
                       np.array([[0., float('nan'), 0.]]), np.zeros((0, 3)),
                       np.broadcast_to(np.zeros((1, 3)), (MAX_PIXELS + 1, 3))):
            with self.subTest(shape=pixels.shape), self.assertRaises(RigError): apply(effect(), pixels)


if __name__ == '__main__':
    unittest.main()
