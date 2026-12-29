"""Offline straight-alpha mipmap regression with hand-checkable fixtures."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_textures as textures


def decoded(pixels):
    return textures.DecodedTexture(
        np.asarray(pixels, dtype=np.float32), 'PNG', '0' * 64,
        'base-color', 'linear-srgb')


class MipmapAlphaOracleTests(unittest.TestCase):
    def test_straight_alpha_weighting_transparent_and_opaque_blocks(self):
        pixels = np.array([
            [[1, 0, 0, 0], [0, 0, 1, .25]],
            [[0, 1, 0, .75], [1, 1, 0, 1]],
        ], dtype=np.float32)
        image = decoded(pixels)
        original = pixels.copy()

        result = textures.mipmaps(image)[0]

        # Alpha-weighted RGB: ([0, 0, .25] + [0, .75, 0] + [1, 1, 0]) / 2.
        np.testing.assert_allclose(result[0, 0], [.5, .875, .125, .5], atol=1e-7)
        np.testing.assert_array_equal(image.pixels, original)
        np.testing.assert_array_equal(textures.mipmaps(image)[0], result)

        transparent = decoded(np.array([
            [[1, 0, 1, 0], [0, 1, 0, 0]],
            [[0, 0, 1, 0], [1, 1, 0, 0]],
        ], dtype=np.float32))
        np.testing.assert_array_equal(textures.mipmaps(transparent)[0][0, 0], [0, 0, 0, 0])

        opaque = decoded(np.array([
            [[1, 0, 0, 1], [0, 0, 1, 1]],
            [[0, 1, 0, 1], [1, 1, 0, 1]],
        ], dtype=np.float32))
        np.testing.assert_allclose(textures.mipmaps(opaque)[0][0, 0], [.5, .5, .25, 1], atol=1e-7)

    def test_odd_sized_final_level_matches_area_weighted_oracle(self):
        pixels = np.array([
            [[1, 0, 0, .1], [0, 1, 0, .2], [0, 0, 1, .3]],
            [[1, 1, 0, .4], [1, 0, 1, .5], [0, 1, 1, .6]],
            [[.2, .4, .6, .7], [.8, .3, .1, .8], [.4, .9, .2, .9]],
        ], dtype=np.float32)
        image = decoded(pixels)
        original = pixels.copy()

        # Independent full-domain area oracle: the final 1x1 level covers all
        # 3x3 pixels uniformly, so average alpha and alpha-premultiplied RGB.
        alpha = pixels[:, :, 3].astype(np.float64)
        mean_alpha = alpha.mean()
        weighted_rgb = (pixels[:, :, :3].astype(np.float64) * alpha[:, :, None]).mean(axis=(0, 1)) / mean_alpha
        expected = np.append(weighted_rgb, mean_alpha)
        chain = textures.mipmaps(image)

        self.assertEqual(chain[-1].shape, (1, 1, 4))
        np.testing.assert_allclose(chain[-1][0, 0], expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(image.pixels, original)
        again = textures.mipmaps(image)
        self.assertEqual(len(again), len(chain))
        for first, second in zip(chain, again):
            np.testing.assert_array_equal(first, second)


if __name__ == '__main__':
    unittest.main()
