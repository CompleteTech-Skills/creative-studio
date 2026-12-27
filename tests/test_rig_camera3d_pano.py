"""Offline directional-sphere tests for the panorama samplers."""
import sys
import itertools
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_pano import _cube_sample, cubemap_to_equirectangular, equirectangular_to_cubemap


def sphere(d):
    return (d / np.linalg.norm(d, axis=-1, keepdims=True) + 1) / 2


def faces(size, channels=3):
    a = 2 * (np.arange(size) + .5) / size - 1
    u, v = np.meshgrid(a, a)
    one = np.ones_like(u)
    vectors = {'+X': (one, -v, -u), '-X': (-one, -v, u),
               '+Y': (u, one, v), '-Y': (u, -one, -v),
               '+Z': (u, -v, one), '-Z': (-u, -v, -one)}
    result = {k: sphere(np.stack(d, axis=-1)) for k, d in vectors.items()}
    if channels == 4:
        result = {k: np.concatenate((v, np.full((*v.shape[:2], 1), .7)), axis=-1)
                  for k, v in result.items()}
    return result


class PanoramaTest(unittest.TestCase):
    def test_directional_sphere_roundtrip_and_seams(self):
        for channels in (3, 4):
            source = faces(65, channels)
            original = {k: v.copy() for k, v in source.items()}
            pano = cubemap_to_equirectangular(source, 512, 256)
            lon = (np.arange(512) + .5) * 2 * np.pi / 512 - np.pi
            lat = np.pi / 2 - (np.arange(256) + .5) * np.pi / 256
            lo, la = np.meshgrid(lon, lat)
            expected = sphere(np.stack((np.cos(la)*np.sin(lo), np.sin(la),
                                        -np.cos(la)*np.cos(lo)), axis=-1))
            self.assertLess(np.max(np.abs(pano[..., :3] - expected)), .02)
            self.assertLess(np.max(np.abs(pano[:, 0] - pano[:, -1])), .01)
            cube = equirectangular_to_cubemap(pano, 65)
            for key in source:
                self.assertLess(np.max(np.abs(cube[key] - source[key])), .02, key)
                np.testing.assert_array_equal(source[key], original[key])
            before = pano.copy()
            equirectangular_to_cubemap(pano, 65)
            np.testing.assert_array_equal(pano, before)

    def test_independent_panorama_and_cardinal_directions(self):
        width, height, size = 512, 256, 65
        lon = (np.arange(width) + .5) * 2 * np.pi / width - np.pi
        lat = np.pi / 2 - (np.arange(height) + .5) * np.pi / height
        lo, la = np.meshgrid(lon, lat)
        image = sphere(np.stack((np.cos(la)*np.sin(lo), np.sin(la),
                                 -np.cos(la)*np.cos(lo)), axis=-1))
        cube = equirectangular_to_cubemap(image, size)
        reference = faces(size)
        for name, expected in reference.items():
            np.testing.assert_allclose(cube[name][size//2, size//2],
                                       expected[size//2, size//2], atol=.02, rtol=0)
            np.testing.assert_allclose(cube[name], expected, atol=.02, rtol=0)

    def test_cube_edge_uses_adjacent_face(self):
        source = {name: np.zeros((8, 8, 3)) for name in faces(8)}
        source['+X'][:] = 1
        # The equator near the +X/+Z boundary must blend both faces.
        pano = cubemap_to_equirectangular(source, 1024, 512)
        row = 256
        samples = pano[row, 638:643, 0]  # longitude near +45 degrees
        self.assertTrue(np.any((samples > .05) & (samples < .95)), samples)
        np.testing.assert_array_equal(pano, cubemap_to_equirectangular(source, 1024, 512))

    def test_cube_corners_average_all_three_faces(self):
        names = ('+X', '-X', '+Y', '-Y', '+Z', '-Z')
        for size in (1, 8):
            for channels in (3, 4):
                source = [np.arange(size * size * channels).reshape(size, size, channels)
                          + 1000 * f for f in range(6)]
                for x, y, z in itertools.product((-1, 1), repeat=3):
                    corners = ((0 if x > 0 else 1, -z*x, -y),
                               (2 if y > 0 else 3, x, z*y),
                               (4 if z > 0 else 5, x*z, -y))
                    expected = np.mean([source[f][0 if v < 0 else size-1,
                                                   0 if u < 0 else size-1]
                                        for f, u, v in corners], axis=0)
                    for axis in range(3):
                        direction = np.array([x, y, z], dtype=float)
                        direction[axis] *= 1 + 1e-10
                        with self.subTest(size=size, channels=channels, corner=(x, y, z), axis=axis):
                            actual = _cube_sample(source, *(np.array([d]) for d in direction))
                            np.testing.assert_allclose(actual[0], expected, atol=2e-6, rtol=0)

    def test_cube_corner_panorama_mirrors_across_seam(self):
        source = {name: np.zeros((8, 8, 3)) for name in faces(8)}
        source['+Y'][:] = 1
        pano = cubemap_to_equirectangular(source, 1024, 512)
        np.testing.assert_allclose(pano[155, 895], pano[155, 896], atol=1e-12, rtol=0)

    def test_float16_constant_cube_preserves_corner_values(self):
        for channels in (3, 4):
            for value in (1.0, 2.0 ** -24):
                with self.subTest(channels=channels, value=value):
                    source = {name: np.full((1, 1, channels), value, dtype=np.float16)
                              for name in ('+X', '-X', '+Y', '-Y', '+Z', '-Z')}
                    pano = cubemap_to_equirectangular(source, 12, 6)
                    np.testing.assert_allclose(pano, value, rtol=1e-14, atol=0)

    def test_float64_constant_extremes(self):
        limit = np.finfo(np.float64).max
        pixel = np.array([limit, -limit, np.finfo(np.float64).smallest_subnormal])
        image = np.broadcast_to(pixel, (6, 12, 3))
        with np.errstate(over='raise', invalid='raise'):
            with self.subTest(direction='cube to panorama'):
                source = {name: pixel.reshape(1, 1, 3) for name in faces(1)}
                np.testing.assert_array_equal(cubemap_to_equirectangular(source, 12, 6), image)
            with self.subTest(direction='panorama to cube'):
                for face in equirectangular_to_cubemap(image, 17).values():
                    np.testing.assert_array_equal(face, np.broadcast_to(pixel, face.shape))

    def test_validation(self):
        source = faces(5)
        for bad in ({k: v for k, v in source.items() if k != '+X'},
                    dict(source, **{'+X': np.zeros((4, 4, 3))}),
                    dict(source, **{'+X': np.zeros((5, 5, 4))})):
            with self.assertRaises(ValueError):
                cubemap_to_equirectangular(bad, 20, 10)
        for width, height in ((10, 6), (0, 0), (32770, 16385), (True, 1)):
            with self.assertRaises(ValueError):
                cubemap_to_equirectangular(source, width, height)
        for image in (np.zeros((5, 9, 3)), np.zeros((5, 10, 2))):
            with self.assertRaises(ValueError):
                equirectangular_to_cubemap(image, 5)
        for size in (0, True, 16385):
            with self.assertRaises(ValueError):
                equirectangular_to_cubemap(np.zeros((5, 10, 3)), size)


if __name__ == '__main__':
    unittest.main()
