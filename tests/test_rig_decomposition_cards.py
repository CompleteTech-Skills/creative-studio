"""Verified decomposition crops become correctly placed textured cards."""
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from character_decomposition import create_decomposition
from decomposition_fixtures import make_fixture, FIXTURE_ORIGIN
from test_decomposition_package import approved_fixture
from bridge_2d_to_3d_cards import cards_from_decomposition
from rig_models import validate_geometry


class CardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_approved_asymmetric_overlap_layout_and_texture(self):
        _, run, manifest = approved_fixture(self.root, 'overlap')
        result = cards_from_decomposition(run, scale_meters=2, layer_spacing=.03)
        validate_geometry(result.geometry)
        self.assertTrue(result.provenance['accepted'])
        self.assertEqual(result.provenance['source_sha256'], manifest['source']['sha256'])
        height = manifest['canvas']['height']
        scale = 2 / height
        boxes = [c['bbox'] for c in manifest['components']]
        self.assertTrue(any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                            for i, a in enumerate(boxes) for b in boxes[i+1:]))
        for component, mesh, card in zip(manifest['components'], result.geometry.meshes, result.provenance['components']):
            x0, y0, x1, y1 = component['bbox']
            z = component['z_index'] * .03
            expected = [[x0*scale, (height-y1)*scale, z], [x1*scale, (height-y1)*scale, z],
                        [x1*scale, (height-y0)*scale, z], [x0*scale, (height-y0)*scale, z]]
            np.testing.assert_allclose(mesh.positions, expected)
            self.assertGreater(np.cross(mesh.positions[mesh.triangles[0, 1]]-mesh.positions[mesh.triangles[0, 0]],
                                        mesh.positions[mesh.triangles[0, 2]]-mesh.positions[mesh.triangles[0, 0]])[2], 0)
            np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'], [[0,1],[1,1],[1,0],[0,0]])
            pivot = component['pivot']
            self.assertEqual(card['pivot'], [pivot[0]*scale, (height-pivot[1])*scale, z] if pivot else None)
            material = result.geometry.materials[mesh.material]
            self.assertEqual(material['alphaMode'], 'BLEND')
            texture = result.geometry.textures[material['pbrMetallicRoughness']['baseColorTexture']['index']]
            image = result.geometry.images[texture['source']]
            self.assertEqual(image.data, (run / component['asset']['path']).read_bytes())
            with Image.open(io.BytesIO(image.data)) as actual, Image.open(run / component['asset']['path']) as original:
                self.assertEqual(actual.convert('RGBA').tobytes(), original.convert('RGBA').tobytes())

    def test_pending_requires_opt_in_and_retains_review(self):
        fixture = make_fixture(self.root / 'art', 'alpha')
        run = self.root / 'run'
        manifest = create_decomposition(fixture.source, run, annotations=fixture.annotation, origin=FIXTURE_ORIGIN, fixture=True)
        with self.assertRaisesRegex(ValueError, 'approv'):
            cards_from_decomposition(run)
        result = cards_from_decomposition(run, allow_unreviewed=True)
        self.assertFalse(result.provenance['accepted'])
        self.assertEqual(result.provenance['review'], manifest['review'])
        self.assertEqual(result.provenance['components'][0]['review'], manifest['components'][0]['review'])
        # Translucent source pixels survive without a binary alpha cutoff.
        alphas = []
        for image in result.geometry.images:
            with Image.open(io.BytesIO(image.data)) as decoded:
                alphas.extend(decoded.getchannel('A').getdata())
        self.assertTrue(any(0 < alpha < 255 for alpha in alphas))

    def test_tampered_source_and_crop_fail(self):
        _, run, manifest = approved_fixture(self.root, 'overlap')
        for descriptor in (manifest['source'], manifest['components'][0]['asset']):
            path = run / descriptor['path']
            original = path.read_bytes()
            path.write_bytes(original + b'tamper')
            with self.assertRaises(ValueError):
                cards_from_decomposition(run)
            path.write_bytes(original)

    def test_bad_scales_fail(self):
        _, run, _ = approved_fixture(self.root, 'pixel')
        for value in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cards_from_decomposition(run, scale_meters=value)
        for value in (-1, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cards_from_decomposition(run, layer_spacing=value)
