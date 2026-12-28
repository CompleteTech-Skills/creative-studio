import copy
import io
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh, TextureImage
from rig_gltf import read_gltf
from uv_diagnostics import inspect_uvs
from uv_pack import pack_atlas, export_atlas


def fixture():
    meshes, images, textures, materials = [], [], [], []
    for i, (w, h) in enumerate([(4, 6), (7, 3), (5, 5), (3, 4)]):
        image = Image.new('RGBA', (w, h))
        for y in range(h):
            for x in range(w):
                image.putpixel((x, y), (i * 40, x * 20, y * 20, 255))
        buf = io.BytesIO(); image.save(buf, format='PNG')
        images.append(TextureImage(str(i), 'image/png', buf.getvalue()))
        textures.append({'source': i, 'sampler': 0})
        materials.append({'pbrMetallicRoughness': {'baseColorTexture': {'index': i}}})
        meshes.append(Mesh(str(i), np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]),
                           np.array([[0, 1, 2], [0, 2, 3]]), i,
                           {'TEXCOORD_0': np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])}))
    return Geometry(meshes, materials, images, textures, [{'wrapS': 33071, 'wrapT': 33071}])


class AtlasTests(unittest.TestCase):
    def test_nearest_edge_samples_stay_in_tile_after_export(self):
        g = fixture()
        g.meshes = g.meshes[:2]
        g.samplers[0].update(magFilter=9728, minFilter=9728)
        g.meshes[0].attributes['TEXCOORD_0'][:] = [1., .25]
        g.meshes[1].attributes['TEXCOORD_0'][:] = [0., 1.]
        with tempfile.TemporaryDirectory() as td:
            glb, png = Path(td)/'atlas.glb', Path(td)/'atlas.png'
            export_atlas(g, (16, 8), 0, glb, png)
            doc = read_gltf(glb)
            image = Image.open(png).convert('RGBA')
            for part, expected in zip(doc.json['meshes'], [(0, 60, 20, 255), (40, 0, 40, 255)]):
                uv = doc.accessor(part['primitives'][0]['attributes']['TEXCOORD_0'])
                for u, v in uv:
                    px = min(15, max(0, int(float(u)*16)))
                    py = min(7, max(0, int(float(v)*8)))
                    self.assertEqual(image.getpixel((px, py)), expected)

    def test_export_rejects_float32_face_collapse_before_publication(self):
        g = fixture()
        g.meshes[0].positions[:, 0] += 2**24
        with tempfile.TemporaryDirectory() as td:
            glb, png = Path(td)/'atlas.glb', Path(td)/'atlas.png'
            glb.write_bytes(b'old glb'); png.write_bytes(b'old png')
            with self.assertRaisesRegex(ValueError, 'Encoded'):
                export_atlas(g, (24, 24), 0, glb, png)
            self.assertEqual(glb.read_bytes(), b'old glb')
            self.assertEqual(png.read_bytes(), b'old png')

    def test_shared_attributes_are_remapped_independently(self):
        g = fixture()
        g.meshes = g.meshes[:2]
        g.meshes[1].attributes = g.meshes[0].attributes
        original = g.meshes[0].attributes['TEXCOORD_0'].copy()
        packed, rects = pack_atlas(g, (16, 8))
        self.assertIsNot(packed.meshes[0].attributes, packed.meshes[1].attributes)
        for mesh, (x, y, w, h) in zip(packed.meshes, rects):
            np.testing.assert_allclose(mesh.attributes['TEXCOORD_0'], (original * [w, h] + [x, y]) / [16, 8])
        np.testing.assert_array_equal(g.meshes[0].attributes['TEXCOORD_0'], original)

    def test_limits_and_fit_precede_raster_allocation(self):
        fixture_prebuilt = fixture()
        with patch('uv_pack.Image.Image.convert', side_effect=AssertionError('decoded')), \
             patch('uv_pack.Image.new', side_effect=AssertionError('allocated')):
            with self.assertRaisesRegex(ValueError, 'fit'):
                pack_atlas(fixture_prebuilt, (5, 5), 2)
            with self.assertRaisesRegex(ValueError, 'budget'):
                pack_atlas(fixture_prebuilt, (8192, 4096))

    def test_16_bit_grayscale_rejected(self):
        g = fixture()
        image = Image.fromarray(np.array([[16384, 49152]], dtype=np.uint16))
        data = io.BytesIO(); image.save(data, format='PNG')
        g.images[0] = TextureImage('gray', 'image/png', data.getvalue())
        with self.assertRaisesRegex(ValueError, '16-bit grayscale'):
            pack_atlas(g, (24, 24))

    def test_export_rejects_aliases_and_non_glb(self):
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / 'atlas.glb'
            glb.write_bytes(b'original')
            png = Path(td) / 'atlas.png'
            with self.assertRaisesRegex(ValueError, 'distinct'):
                export_atlas(fixture(), (24, 24), 0, glb, glb)
            try:
                png.symlink_to(glb)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaisesRegex(ValueError, 'distinct'):
                    export_atlas(fixture(), (24, 24), 0, glb, png)
            with self.assertRaisesRegex(ValueError, 'glb'):
                export_atlas(fixture(), (24, 24), 0, Path(td) / 'atlas.gltf', png)
            self.assertEqual(glb.read_bytes(), b'original')

    def test_pack_and_readback(self):
        source = fixture(); original = copy.deepcopy(source)
        packed, rects = pack_atlas(source, (24, 24), 2)
        again, rects2 = pack_atlas(source, (24, 24), 2)
        self.assertEqual(rects, rects2)
        self.assertEqual(packed.images[0].data, again.images[0].data)
        for a, b in zip(source.meshes, original.meshes):
            np.testing.assert_array_equal(a.attributes['TEXCOORD_0'], b.attributes['TEXCOORD_0'])
            self.assertEqual(a.material, b.material)
        image = Image.open(io.BytesIO(packed.images[0].data)).convert('RGBA')
        for i, (x, y, w, h) in enumerate(rects):
            self.assertGreaterEqual(x, 2); self.assertGreaterEqual(y, 2)
            self.assertLessEqual(x+w+2, 24); self.assertLessEqual(y+h+2, 24)
            self.assertEqual(image.getpixel((x, y)), (i*40, 0, 0, 255))
            self.assertEqual(image.getpixel((x+w-1, y+h-1)), (i*40, (w-1)*20, (h-1)*20, 255))
            self.assertEqual(image.getpixel((x-1, y)), (0, 0, 0, 0))
            for x2, y2, w2, h2 in rects[i+1:]:
                self.assertTrue(x+w+4 <= x2 or x2+w2+4 <= x or y+h+4 <= y2 or y2+h2+4 <= y)
        merged = Mesh('combined', np.concatenate([m.positions for m in packed.meshes]),
                      np.concatenate([m.triangles + i*4 for i, m in enumerate(packed.meshes)]),
                      attributes={'TEXCOORD_0': np.concatenate([m.attributes['TEXCOORD_0'] for m in packed.meshes])})
        self.assertEqual(inspect_uvs(merged)['overlapping_triangle_pairs'], 0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'atlas.glb'; png = Path(td)/'atlas.png'
            self.assertEqual(export_atlas(source, (24, 24), 2, path, png), rects)
            self.assertEqual(png.read_bytes(), packed.images[0].data)
            doc = read_gltf(path)
            buffer, offset, length, _ = doc.view(doc.json['images'][0]['bufferView'])
            image = Image.open(io.BytesIO(buffer[offset:offset+length])).convert('RGBA')
            self.assertEqual(len(doc.json['materials']), 1)
            for i, part in enumerate(doc.json['meshes']):
                uv = doc.accessor(part['primitives'][0]['attributes']['TEXCOORD_0'])
                x, y, w, h = rects[i]
                np.testing.assert_allclose(uv, np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])/24, atol=1e-7)
                # The sampler clamps only at the atlas edges.
                for j, expected in [(0, (i*40, 0, 0, 255)), (2, (i*40, (w-1)*20, (h-1)*20, 255))]:
                    u, v = uv[j]; px = min(23, max(0, int(float(u)*24))); py = min(23, max(0, int(float(v)*24)))
                    self.assertEqual(image.getpixel((px, py)), expected)

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, 'fit'): pack_atlas(fixture(), (5, 5), 2)
        g = fixture(); g.samplers.append({'wrapS': 10497}); g.textures[1]['sampler'] = 1
        with self.assertRaisesRegex(ValueError, 'sampler'): pack_atlas(g, (24, 24), 2)
        g = fixture(); g.materials[0]['normalTexture'] = {'index': 0}
        with self.assertRaisesRegex(ValueError, 'material'): pack_atlas(g, (24, 24), 2)
        g = fixture(); g.meshes[0].attributes['TEXCOORD_0'][0, 0] = -0.1
        with self.assertRaisesRegex(ValueError, 'UV'): pack_atlas(g, (24, 24), 2)

if __name__ == '__main__': unittest.main()
