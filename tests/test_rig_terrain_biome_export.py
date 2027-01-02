import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_biomes import classify_biomes
from terrain_biome_export import export_biome_assets


class TerrainBiomeExportTest(unittest.TestCase):
    def setUp(self):
        # A 9x9 sample grid over an anisotropic footprint, with an abrupt cliff,
        # stream bank and a high snowy shelf in the far corner.
        n = 9
        heights = np.zeros((n, n))
        heights[:, 4:] = 8
        heights[6:, 6:] = 16
        self.terrain = Heightfield(width=16, depth=32, resolution=n,
                                   elevation=16, heights=heights)
        streams = np.zeros((n, n), dtype=bool)
        streams[2, 1] = True
        lakes = np.zeros((n, n))
        lakes[3, 1] = 1
        self.result = classify_biomes(self.terrain, streams, lakes)

    def export(self, path):
        export_biome_assets(self.terrain, self.result, path)

    def test_writes_oriented_assets_metadata_and_exact_portable_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'assets'
            self.export(destination)
            rgba = np.asarray(Image.open(destination / 'weights.png').convert('RGBA'))
            npy_weights = np.load(destination / 'weights.npy', allow_pickle=False)
            self.assertEqual(rgba.shape, (9, 9, 4))
            self.assertEqual(npy_weights.shape, (9, 9, 4))
            np.testing.assert_array_equal(npy_weights, self.result['weights'])
            # PNG row zero is terrain z row zero; do not silently flip the map.
            np.testing.assert_allclose(rgba[2, 1] / 255, self.result['weights'][2, 1], atol=1 / 255, rtol=0)
            np.testing.assert_allclose(rgba[8, 8] / 255, self.result['weights'][8, 8], atol=1 / 255, rtol=0)
            self.assertGreater(rgba[1, 3, 0], 200)  # cliff rock remains in channel R
            self.assertGreater(rgba[8, 8, 3], 100)  # snowy peak remains in channel A
            self.assertTrue(np.all(rgba.astype(np.uint16).sum(axis=-1) == 255))

            for density_name in ('vegetation', 'rock'):
                image = np.asarray(Image.open(destination / (density_name + '.png')).convert('L'))
                data = np.load(destination / (density_name + '.npy'), allow_pickle=False)
                np.testing.assert_array_equal(data, self.result['densities'][density_name])
                np.testing.assert_allclose(image / 255, data, atol=1 / 255, rtol=0)
            metadata = json.loads((destination / 'metadata.json').read_text())
            self.assertEqual(metadata['channels'], list(self.result['channels']))
            self.assertEqual(metadata['resolution'], 9)
            self.assertEqual(metadata['width'], self.terrain.width)
            self.assertEqual(metadata['depth'], self.terrain.depth)
            self.assertIn(metadata['orientation'], ('row0_is_negative_z', 'top_row_is_negative_z'))

    def test_quantization_is_joint_and_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp) / 'first', Path(temp) / 'second'
            self.export(first)
            self.export(second)
            for name in ('weights.png', 'vegetation.png', 'rock.png', 'weights.npy',
                         'vegetation.npy', 'rock.npy', 'metadata.json'):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            rgba = np.asarray(Image.open(first / 'weights.png').convert('RGBA'))
            np.testing.assert_array_equal(rgba.astype(np.uint16).sum(axis=-1), 255)
            # Includes pixels where the fourth (snow) weight is zero: all four
            # channels still share one deterministic 255-unit budget.
            self.assertTrue(np.any(rgba[..., 3] == 0))
            self.assertTrue(np.all(rgba.astype(np.uint16).sum(axis=-1) == 255))

    def test_rejects_invalid_classification_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            bad_results = []
            for mutate in (
                lambda a: a[:, :, :3],
                lambda a: np.full_like(a, np.nan),
                lambda a: np.full_like(a, -1),
                lambda a: np.zeros((8, 9, 4)),
                lambda a: np.full_like(a, np.inf),
            ):
                malformed = dict(self.result)
                malformed['weights'] = mutate(self.result['weights'].copy())
                bad_results.append(malformed)
            for i, result in enumerate(bad_results):
                with self.subTest(case=i), self.assertRaises((ValueError, TypeError)):
                    export_biome_assets(self.terrain, result, Path(temp) / f'bad-{i}')

    def test_destination_must_be_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'existing'
            destination.mkdir()
            with self.assertRaises((FileExistsError, ValueError)):
                self.export(destination)
            self.assertEqual(list(destination.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
