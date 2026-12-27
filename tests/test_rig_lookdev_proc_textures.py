"""Decode generated files and check the portable texture contracts."""
import hashlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import validate_resource
from lookdev_procedural_textures import generate_texture_set
from lookdev_textures import verify_texture_document


class ProceduralTexturesTests(unittest.TestCase):
    def test_decoded_maps_and_contracts(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            with self.subTest(kind=kind):
                result = generate_texture_set(kind, width=79, height=65, seed=17)
                self.assertEqual(set(result['maps']), {'base_color', 'height', 'normal', 'metallic', 'roughness', 'ao'})
                for name, payload in result['maps'].items():
                    doc = result['documents'][name]
                    validate_resource(doc)
                    verify_texture_document(doc, payload)
                    self.assertEqual(doc['file']['sha256'], hashlib.sha256(payload).hexdigest())
                    self.assertEqual(doc['file']['bytes'], len(payload))
                    with Image.open(io.BytesIO(payload)) as image:
                        self.assertEqual(image.size, (79, 65))
                        self.assertEqual(image.mode, 'RGBA' if name == 'base_color' else 'RGB' if name == 'normal' else 'L')
                        pixels = np.array(image)
                    np.testing.assert_array_equal(pixels[0], pixels[-1])
                    np.testing.assert_array_equal(pixels[:, 0], pixels[:, -1])
                    self.assertEqual(doc['encoding'], 'srgb' if name == 'base_color' else 'data')
                    if name == 'normal':
                        vectors = pixels.astype(float) / 127.5 - 1
                        self.assertLessEqual(np.max(np.abs(np.linalg.norm(vectors, axis=-1) - 1)), 0.02)
                        self.assertTrue(np.all(pixels[..., 2] > 128))
                    if name in ('height', 'roughness', 'ao'):
                        self.assertGreater(np.ptp(pixels), 0)
                metallic = np.array(Image.open(io.BytesIO(result['maps']['metallic'])))
                self.assertEqual(int(metallic[0, 0]), 255 if kind == 'brushed_metal' else 0)

    def test_normal_direction_matches_wrapped_height(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            maps = generate_texture_set(kind, width=65, height=65, seed=9)['maps']
            height = np.asarray(Image.open(io.BytesIO(maps['height'])), dtype=float)[:-1, :-1] / 255
            normals = np.asarray(Image.open(io.BytesIO(maps['normal'])), dtype=float)[:-1, :-1] / 127.5 - 1
            dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
            dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
            self.assertGreater(np.corrcoef(-dx.ravel(), normals[..., 0].ravel())[0, 1], 0.97)
            self.assertGreater(np.corrcoef(dy.ravel(), normals[..., 1].ravel())[0, 1], 0.97)

    def test_seed_repeatability_and_variation(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            a = generate_texture_set(kind, width=64, height=48, seed=2)
            b = generate_texture_set(kind, width=64, height=48, seed=2)
            c = generate_texture_set(kind, width=64, height=48, seed=3)
            self.assertEqual(a, b)
            for name in ('base_color', 'height', 'normal', 'roughness', 'ao'):
                self.assertNotEqual(a['maps'][name], c['maps'][name], (kind, name))

    def test_invalid_parameters_rejected_before_allocation(self):
        for kwargs in ({'width': 4097}, {'height': 0}, {'width': 4096, 'height': 4096},
                       {'width': True}, {'seed': -1}, {'seed': True}, {'kind': 'wood_grain'}):
            params = {'kind': 'brushed_metal'}
            params.update(kwargs)
            with self.subTest(params=params), patch('numpy.arange', side_effect=AssertionError('allocated')):
                with self.assertRaises(ValueError):
                    generate_texture_set(**params)


if __name__ == '__main__':
    unittest.main()
