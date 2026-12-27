"""Decode generated files and check the portable texture contracts."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, validate_resource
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

    def test_normals_track_both_axes_at_unequal_resolutions(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            samples = []
            for width, height in ((257, 129), (129, 257)):
                payload = generate_texture_set(kind, width=width, height=height, seed=7)['maps']['normal']
                with Image.open(io.BytesIO(payload)) as image:
                    pixels = np.asarray(image, dtype=int)
                samples.append(pixels[::1 if height == 129 else 2, ::1 if width == 129 else 2])
            with self.subTest(kind=kind):
                self.assertLessEqual(np.abs(samples[0] - samples[1]).max(), 2)

    def test_seed_repeatability_and_variation(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            a = generate_texture_set(kind, width=64, height=48, seed=2)
            b = generate_texture_set(kind, width=64, height=48, seed=2)
            c = generate_texture_set(kind, width=64, height=48, seed=3)
            self.assertEqual(a, b)
            for name in ('base_color', 'height', 'normal', 'roughness', 'ao'):
                self.assertNotEqual(a['maps'][name], c['maps'][name], (kind, name))

    def test_variants_share_one_registry(self):
        entries = []
        payloads = {}
        documents = []
        for kind in ('brushed_metal', 'woven_fabric'):
            for seed, width, height in ((2, 64, 48), (3, 64, 48), (2, 65, 48), (2, 64, 49)):
                result = generate_texture_set(kind, seed=seed, width=width, height=height)
                for name, doc in result['documents'].items():
                    entries.append((f'{len(entries)}.json', json.dumps(doc).encode()))
                    path = doc['file']['path']
                    self.assertNotIn(path, payloads.keys())
                    payloads[path] = result['maps'][name]
                    documents.append(doc)

        registry = Registry(entries, payloads=payloads)
        for doc in documents:
            ref = registry.reference(doc['id'], doc['version'])
            self.assertEqual(registry.get(ref), doc)

    def test_large_occlusion_has_contrast_and_seed_variation(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            previous = None
            for seed in (2, 3):
                with self.subTest(kind=kind, seed=seed):
                    payload = generate_texture_set(kind, width=2048, height=2048, seed=seed)['maps']['ao']
                    with Image.open(io.BytesIO(payload)) as image:
                        pixels = np.asarray(image)
                    self.assertGreater(int(pixels.max()) - int(pixels.min()), 5)
                    if previous is not None:
                        self.assertNotEqual(previous, payload)
                    previous = payload

    def test_occlusion_tracks_both_axes_at_unequal_resolutions(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            samples = []
            for width, height in ((257, 129), (129, 257)):
                payload = generate_texture_set(kind, width=width, height=height, seed=7)['maps']['ao']
                with Image.open(io.BytesIO(payload)) as image:
                    pixels = np.asarray(image, dtype=int)
                samples.append(pixels[::1 if height == 129 else 2, ::1 if width == 129 else 2])
            with self.subTest(kind=kind):
                self.assertLessEqual(np.abs(samples[0] - samples[1]).max(), 2)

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
