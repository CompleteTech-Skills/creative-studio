"""Renderer-independent numerical acceptance for density-to-flipbook baking.

This fixture treats operator RGB as scene-linear and stores its clamped [0, 1]
values directly in 8-bit PNG channels (no display transfer function). Coverage
is a density-derived alpha mask; depth is an explicit per-slice camera-distance
ramp. Tangent normals come from the normalized negative density gradient.
"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx_compositor_fx import apply_aerial_haze, apply_heat_haze
from vfx_flipbook_bake import bake_flipbook
from vfx_volume_fields import cumulus_density


DIMENSIONS = (18, 18, 18)
FRAME_COUNT = 16


def _rgba_from_linear(rgb, coverage):
    """Quantize scene-linear RGB directly to bytes; alpha is coverage bytes."""
    rgba = np.empty((*coverage.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    rgba[..., 3] = np.rint(np.clip(coverage, 0.0, 1.0) * 255).astype(np.uint8)
    rgba[rgba[..., 3] == 0, :3] = 0
    return Image.fromarray(rgba, mode='RGBA')


def _normal_rgba(volume, z, coverage):
    """Encode unit normals from the 3D density gradient into tangent-space RGBA."""
    dz, dy, dx = np.gradient(volume.astype(np.float32))
    dz, dy, dx = dz[z], dy[z], dx[z]
    vectors = np.stack((-dx, -dy, -dz), axis=-1)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    vectors = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 1e-12)
    vectors[lengths[..., 0] <= 1e-12, 2] = 1.0
    encoded = np.rint(np.clip((vectors + 1.0) * 127.5, 0, 255)).astype(np.uint8)
    alpha = np.rint(np.clip(coverage, 0.0, 1.0) * 255).astype(np.uint8)[..., None]
    encoded = np.concatenate((encoded, alpha), axis=-1)
    encoded[encoded[..., 3] == 0, :3] = 0
    return Image.fromarray(encoded, mode='RGBA')


def _fixture(seed):
    volume = cumulus_density(DIMENSIONS, seed=seed, frequency=2, octaves=2, slab_depth=2)
    colors, normals, masks, depths = [], [], [], []
    # Skip the padded boundary and select sixteen strictly ordered z planes.
    planes = np.linspace(1, DIMENSIONS[0] - 2, FRAME_COUNT, dtype=int)
    assert len(np.unique(planes)) == FRAME_COUNT
    for index, z in enumerate(planes):
        density = volume[z]
        coverage = np.clip(density * 1.8, 0.0, 1.0).astype(np.float32)
        yy, xx = np.indices(density.shape, dtype=np.float32)
        # Distinct linear base color makes frame order observable in the atlas.
        base = np.stack(np.broadcast_arrays(0.18 + xx / 100, 0.22 + yy / 110,
                                            np.full(density.shape, 0.30 + index / 100)),
                        axis=-1).astype(np.float32)
        depth = np.full(density.shape, 0.5 + index * 0.12, dtype=np.float32)
        heated = apply_heat_haze(base, depth, coverage, time_s=index * 0.17,
                                 amplitude_px=0.7, freq=0.19)
        processed = apply_aerial_haze(heated, depth, (0.62, 0.70, 0.82),
                                      density=0.32, mask=coverage)
        unmasked = coverage == 0
        if not (np.array_equal(heated[unmasked], base[unmasked])
                and np.array_equal(processed[unmasked], base[unmasked])):
            raise AssertionError('zero-coverage operator pixels must preserve base RGB')
        colors.append(_rgba_from_linear(processed, coverage))
        normals.append(_normal_rgba(volume, z, coverage))
        masks.append(coverage)
        depths.append(depth)
    return volume, colors, normals, masks, depths


class VolumetricsAcceptanceTests(unittest.TestCase):
    def test_seeded_density_to_processed_paired_flipbook_pngs(self):
        volume_a, colors, normals, masks, depths = _fixture(2718)
        repeated, repeated_colors, repeated_normals, _, _ = _fixture(2718)
        changed, changed_colors, changed_normals, _, _ = _fixture(2719)

        self.assertEqual(volume_a.shape, DIMENSIONS)
        self.assertTrue(np.array_equal(volume_a, repeated))
        self.assertFalse(np.array_equal(volume_a, changed))
        self.assertTrue(any(first.tobytes() != second.tobytes()
                            for first, second in zip(colors, changed_colors)))
        self.assertTrue(any(first.tobytes() != second.tobytes()
                            for first, second in zip(normals, changed_normals)))
        self.assertEqual(len(colors), FRAME_COUNT)
        self.assertEqual(len(normals), FRAME_COUNT)
        self.assertTrue(all(np.any(mask > 0) and np.any(mask == 0) for mask in masks))
        self.assertTrue(all(np.any(depths[i] < depths[i + 1]) for i in range(FRAME_COUNT - 1)))
        for actual, expected in zip(colors, repeated_colors):
            self.assertEqual(actual.tobytes(), expected.tobytes())
        for actual, expected in zip(normals, repeated_normals):
            self.assertEqual(actual.tobytes(), expected.tobytes())

        color_atlas, normal_atlas, rects = bake_flipbook(
            colors, normals, cols=4, rows=4, gutter=1, power_of_two=False)
        self.assertEqual(len(rects), FRAME_COUNT)
        self.assertEqual(rects, [(x * 20 + 1, y * 20 + 1, x * 20 + 19, y * 20 + 19)
                                 for y in range(4) for x in range(4)])

        with tempfile.TemporaryDirectory() as directory:
            color_path = Path(directory) / 'color.png'
            normal_path = Path(directory) / 'normal.png'
            color_atlas.save(color_path)
            normal_atlas.save(normal_path)
            decoded_color = Image.open(color_path).convert('RGBA')
            decoded_normal = Image.open(normal_path).convert('RGBA')
            for index, rect in enumerate(rects):
                self.assertEqual(decoded_color.crop(rect).tobytes(), colors[index].tobytes())
                self.assertEqual(decoded_normal.crop(rect).tobytes(), normals[index].tobytes())
                color_pixels = np.asarray(decoded_color.crop(rect))
                normal_pixels = np.asarray(decoded_normal.crop(rect))
                self.assertTrue(np.array_equal(color_pixels[..., 3], normal_pixels[..., 3]))
                self.assertTrue(np.array_equal(color_pixels[..., 3],
                                                np.rint(masks[index] * 255).astype(np.uint8)))
                self.assertTrue(np.all(color_pixels[color_pixels[..., 3] == 0, :3] == 0))
                self.assertTrue(np.all(normal_pixels[normal_pixels[..., 3] == 0, :3] == 0))
                visible_normals = normal_pixels[normal_pixels[..., 3] > 0, :3].astype(np.float32) / 127.5 - 1
                lengths = np.linalg.norm(visible_normals, axis=1)
                self.assertTrue(np.allclose(lengths, 1.0, atol=0.015))


if __name__ == '__main__':
    unittest.main()
