"""Directional tangent-normal checks for generated single-strand hair cards."""
import io
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import groom_textures


def _pixels(png):
    with Image.open(io.BytesIO(png)) as image:
        image.load()
        return np.asarray(image).copy()


def _decoded_normal(normal_pixels):
    return normal_pixels.astype(np.float64) / 127.5 - 1.0


class GroomNormalOrientationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        maps = groom_textures.generate_textures(
            width=1024, height=512, seed=0, strand_count=1)
        cls.opacity = _pixels(maps['alpha_opacity']).astype(np.int16)
        cls.normal_pixels = _pixels(maps['normal_opengl'])
        cls.normals = _decoded_normal(cls.normal_pixels)

    def _assert_directional_orientation(self, normals):
        # Exclude the root boundary and the final quarter, where the global tip
        # fade changes coverage independently of the strand's curved sides.
        y_start, y_stop = 8, int(self.opacity.shape[0] * .75)
        alpha = self.opacity[y_start:y_stop]
        normal = normals[y_start:y_stop]

        dx = alpha[:, 2:] - alpha[:, :-2]
        nx = normal[:, 1:-1, 0]
        horizontal = (np.abs(dx) >= 12) & (alpha[:, 1:-1] >= 8)
        for sign in (-1, 1):
            selected = horizontal & (np.sign(dx) == sign)
            self.assertGreater(np.count_nonzero(selected), 0,
                               f'no strong horizontal coverage slopes with sign {sign}')
            self.assertTrue(np.all(np.sign(nx[selected]) == -sign),
                            'red must oppose increasing horizontal coverage')

        dy = alpha[2:, :] - alpha[:-2, :]
        ny = normal[1:-1, :, 1]
        vertical = (np.abs(dy) >= 12) & (alpha[1:-1, :] >= 8)
        for sign in (-1, 1):
            selected = vertical & (np.sign(dy) == sign)
            self.assertGreater(np.count_nonzero(selected), 0,
                               f'no strong vertical coverage slopes with sign {sign}')
            self.assertTrue(np.all(np.sign(ny[selected]) == sign),
                            'green must follow increasing downward coverage')

    def test_curved_strand_normals_follow_both_coverage_directions(self):
        self._assert_directional_orientation(self.normals)

        lengths = np.linalg.norm(self.normals, axis=2)
        # Eight-bit component quantization can perturb a unit vector by about
        # 0.007 in length; this tolerance allows that rounding at every pixel.
        np.testing.assert_allclose(lengths, 1.0, atol=0.012, rtol=0)

        outside = np.zeros(self.opacity.shape, dtype=bool)
        neighborhood = np.maximum.reduce([
            self.opacity[row:row + self.opacity.shape[0] - 2,
                         col:col + self.opacity.shape[1] - 2]
            for row in range(3) for col in range(3)])
        outside[1:-1, 1:-1] = neighborhood == 0
        self.assertGreater(np.count_nonzero(outside), 0)
        flat = self.normals[outside]
        np.testing.assert_allclose(flat[:, :2], 0.0, atol=1 / 127.5, rtol=0)
        np.testing.assert_allclose(flat[:, 2], 1.0, atol=0, rtol=0)

    def test_directional_check_rejects_inverted_green_channel(self):
        wrong_green = self.normals.copy()
        wrong_green[:, :, 1] *= -1
        with self.assertRaisesRegex(AssertionError, 'green must follow'):
            self._assert_directional_orientation(wrong_green)


if __name__ == '__main__':
    unittest.main()
