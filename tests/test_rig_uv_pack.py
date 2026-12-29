import copy
import io
import struct
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh, TextureImage
from rig_gltf import read_gltf
from uv_diagnostics import inspect_uvs
from uv_pack import pack_atlas, export_atlas


def fixture(sizes=((4, 6), (7, 3), (5, 5), (3, 4))):
    meshes, images, textures, materials = [], [], [], []
    for i, (w, h) in enumerate(sizes):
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
    return Geometry(meshes, materials, images, textures, [{'wrapS': 33071, 'wrapT': 33071, 'magFilter': 9728, 'minFilter': 9728}])


def png_chunk(kind, data):
    return (struct.pack('>I', len(data)) + kind + data
            + struct.pack('>I', zlib.crc32(kind + data)))


class AtlasTests(unittest.TestCase):
    def test_repeated_uv_layout_skips_overlap_scan(self):
        g = fixture([(4, 4)])
        mesh = g.meshes[0]
        count = 10_000
        mesh.positions = np.tile(mesh.positions, (count, 1))
        mesh.positions[:, 0] += np.repeat(2 * np.arange(count), 4)
        mesh.triangles = (mesh.triangles + 4 * np.arange(count)[:, None, None]).reshape(-1, 3)
        mesh.attributes['TEXCOORD_0'] = np.tile(mesh.attributes['TEXCOORD_0'], (count, 1))

        with patch('uv_diagnostics._overlaps', side_effect=AssertionError('overlap scan')):
            packed, rects = pack_atlas(g, (8, 8))
        self.assertEqual(rects, [(0, 0, 4, 4)])
        np.testing.assert_allclose(packed.meshes[0].attributes['TEXCOORD_0'],
                                   mesh.attributes['TEXCOORD_0'] / 2)

    def test_invalid_uv_arrays(self):
        for uv in (None, np.zeros((4, 3)), np.full((4, 2), np.nan),
                   np.full((4, 2), 0.5 + 0.5j), np.full((4, 2), 1.01)):
            with self.subTest(uv=uv):
                g = fixture([(4, 4)])
                if uv is None:
                    del g.meshes[0].attributes['TEXCOORD_0']
                else:
                    g.meshes[0].attributes['TEXCOORD_0'] = uv
                with self.assertRaises(ValueError):
                    pack_atlas(g, (8, 8))

    def test_unsafe_sampler_combinations(self):
        for mag, minimum in [(9729, 9729), (9728, 9729), (9729, 9728)]:
            with self.subTest(mag=mag, minimum=minimum):
                g = fixture()
                g.samplers[0].update(magFilter=mag, minFilter=minimum)
                with self.assertRaisesRegex(ValueError, 'padding'):
                    pack_atlas(g, (24, 24), 0)
        for minimum in (9984, 9985, 9986, 9987):
            with self.subTest(minimum=minimum):
                g = fixture()
                g.samplers[0]['minFilter'] = minimum
                with self.assertRaisesRegex(ValueError, 'filter'):
                    pack_atlas(g, (24, 24), 1)
        for key in ('magFilter', 'minFilter'):
            with self.subTest(missing=key):
                g = fixture()
                del g.samplers[0][key]
                with self.assertRaisesRegex(ValueError, 'filter'):
                    pack_atlas(g, (24, 24), 1)

    def test_linear_edge_samples_after_export(self):
        def bilinear(image, uv):
            position = uv * image.size - 0.5
            x, y = np.floor(position).astype(int)
            dx, dy = position - (x, y)
            return sum(np.array(image.getpixel((x+i, y+j))) * wx * wy
                       for i, wx in enumerate((1-dx, dx))
                       for j, wy in enumerate((1-dy, dy)))

        for mag, minimum in [(9729, 9729), (9728, 9729), (9729, 9728)]:
            with self.subTest(mag=mag, minimum=minimum), tempfile.TemporaryDirectory() as td:
                g = fixture([(2, 2), (2, 2)])
                g.samplers[0].update(magFilter=mag, minFilter=minimum)
                destination = Path(td) / 'packed'
                export_atlas(g, (8, 4), 1, destination)
                doc = read_gltf(destination / 'model.glb')
                self.assertEqual(doc.json['samplers'], g.samplers)
                buffer, offset, length, _ = doc.view(doc.json['images'][0]['bufferView'])
                with Image.open(io.BytesIO(buffer[offset:offset+length])) as image:
                    for i, part in enumerate(doc.json['meshes']):
                        uv = doc.accessor(part['primitives'][0]['attributes']['TEXCOORD_0'])
                        for point, (u, v) in zip(uv, g.meshes[i].attributes['TEXCOORD_0']):
                            np.testing.assert_allclose(bilinear(image, point),
                                                       (40*i, 20*u, 20*v, 255), atol=1e-5)
                        np.testing.assert_allclose(bilinear(image, (uv[1]+uv[2])/2),
                                                   (40*i, 20, 10, 255), atol=1e-5)

    def assert_nearest_readback(self, g, size, index, coordinate, expected):
        g.samplers[0].update(magFilter=9728, minFilter=9728)
        g.meshes[index].attributes['TEXCOORD_0'][:] = coordinate
        with tempfile.TemporaryDirectory() as td:
            destination = Path(td) / 'packed'
            export_atlas(g, size, 0, destination)
            doc = read_gltf(destination / 'model.glb')
            primitive = doc.json['meshes'][index]['primitives'][0]
            uv = doc.accessor(primitive['attributes']['TEXCOORD_0'])
            with Image.open(destination / 'atlas.png') as image:
                for dtype in (np.float32, np.float64):
                    pixels = np.multiply(uv, size, dtype=dtype)
                    for x, y in pixels.astype(int):
                        self.assertEqual(image.getpixel((int(x), int(y))), expected)

    def test_nearest_upper_edges_round_outward_in_float32(self):
        g = fixture([(5, 5), (1, 5), (6, 1)])
        self.assert_nearest_readback(g, (6, 6), 0, (1., 1.), (0, 80, 80, 255))

    def test_nearest_interior_boundary_after_export(self):
        g = fixture([(12, 12), (2, 2), (12, 2), (2, 2)])
        self.assert_nearest_readback(g, (22, 22), 3, (.5, .5), (120, 20, 20, 255))

    def test_nearest_just_below_interior_boundary_after_export(self):
        g = fixture([(12, 12), (2, 2), (12, 2), (2, 2)])
        below = np.nextafter(np.float32(.5), np.float32(0))
        self.assert_nearest_readback(g, (16, 16), 3, (below, below), (120, 0, 0, 255))

    def test_nearest_edge_samples_stay_in_tile_after_export(self):
        g = fixture()
        g.meshes = g.meshes[:2]
        g.samplers[0].update(magFilter=9728, minFilter=9728)
        g.meshes[0].attributes['TEXCOORD_0'][:] = [1., .25]
        g.meshes[1].attributes['TEXCOORD_0'][:] = [0., 1.]
        with tempfile.TemporaryDirectory() as td:
            destination = Path(td) / 'packed'
            export_atlas(g, (16, 8), 0, destination)
            glb, png = destination / 'model.glb', destination / 'atlas.png'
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
            destination = Path(td) / 'packed'
            with self.assertRaisesRegex(ValueError, 'Encoded'):
                export_atlas(g, (24, 24), 0, destination)
            self.assertEqual(list(Path(td).iterdir()), [])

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

    def test_grayscale_transparency_after_export(self):
        # Each row contains the keyed sample followed by opaque black.
        for depth, key, row, gray in [(1, 1, b'\x80', 255), (2, 1, b'\x40', 85),
                                      (4, 9, b'\x90', 153), (8, 9, b'\x09\x00', 9)]:
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as td:
                header = struct.pack('>IIBBBBB', 2, 1, depth, 0, 0, 0, 0)
                png = (b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', header)
                       + png_chunk(b'tRNS', struct.pack('>H', key))
                       + png_chunk(b'IDAT', zlib.compress(b'\0' + row))
                       + png_chunk(b'IEND', b''))
                g = fixture([(2, 1)])
                g.materials[0]['alphaMode'] = 'MASK'
                g.images[0] = TextureImage('gray', 'image/png', png)
                destination = Path(td) / 'packed'
                export_atlas(g, (2, 1), 0, destination)
                doc = read_gltf(destination / 'model.glb')
                buffer, offset, length, _ = doc.view(doc.json['images'][0]['bufferView'])
                atlas = destination / 'atlas.png'
                self.assertEqual(buffer[offset:offset+length], atlas.read_bytes())
                with Image.open(atlas) as image:
                    self.assertEqual(image.getpixel((0, 0)), (gray, gray, gray, 0))
                    self.assertEqual(image.getpixel((1, 0)), (0, 0, 0, 255))

    def test_16_bit_grayscale_rejected(self):
        g = fixture()
        image = Image.fromarray(np.array([[16384, 49152]], dtype=np.uint16))
        data = io.BytesIO(); image.save(data, format='PNG')
        g.images[0] = TextureImage('gray', 'image/png', data.getvalue())
        with self.assertRaisesRegex(ValueError, '16-bit'):
            pack_atlas(g, (24, 24))

    def test_16_bit_color_rejected_before_conversion(self):
        for color_type, channels in [(2, 3), (4, 2), (6, 4)]:
            with self.subTest(color_type=color_type):
                header = struct.pack('>IIBBBBB', 2, 1, 16, color_type, 0, 0, 0)
                row = b'\0' + b'\x12\x00' * channels + b'\x12\xff' * channels
                png = (b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', header)
                       + png_chunk(b'IDAT', zlib.compress(row)) + png_chunk(b'IEND', b''))
                g = fixture()
                g.images[0] = TextureImage('precise', 'image/png', png)
                with self.assertRaisesRegex(ValueError, '16-bit'):
                    pack_atlas(g, (24, 24))

    def test_export_preserves_existing_destinations(self):
        with tempfile.TemporaryDirectory() as td:
            destination = Path(td) / 'packed'
            destination.write_bytes(b'original')
            with self.assertRaises(FileExistsError):
                export_atlas(fixture(), (24, 24), 0, destination)
            self.assertEqual(destination.read_bytes(), b'original')
            destination.unlink()
            destination.mkdir()
            for name in ('model.glb', 'atlas.png'):
                artifact = destination / name
                artifact.write_bytes(b'original')
                with self.assertRaises(FileExistsError):
                    export_atlas(fixture(), (24, 24), 0, destination)
                self.assertEqual(list(destination.iterdir()), [artifact])
                self.assertEqual(artifact.read_bytes(), b'original')
                artifact.unlink()

    def test_publication_race_preserves_empty_directory(self):
        from atomic_publish import _rename_no_replace

        def race(stage, target):
            self.assertEqual({p.name for p in stage.iterdir()}, {'model.glb', 'atlas.png'})
            target.mkdir()
            _rename_no_replace(stage, target)

        with tempfile.TemporaryDirectory() as td:
            destination = Path(td) / 'packed'
            with patch('uv_pack._rename_no_replace', side_effect=race):
                with self.assertRaises(FileExistsError):
                    export_atlas(fixture(), (24, 24), 0, destination)
            self.assertEqual(list(Path(td).iterdir()), [destination])
            self.assertEqual(list(destination.iterdir()), [])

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
            destination = Path(td) / 'packed'
            path, png = destination / 'model.glb', destination / 'atlas.png'
            self.assertEqual(export_atlas(source, (24, 24), 2, destination), rects)
            self.assertEqual(png.read_bytes(), packed.images[0].data)
            doc = read_gltf(path)
            buffer, offset, length, _ = doc.view(doc.json['images'][0]['bufferView'])
            self.assertEqual(buffer[offset:offset+length], png.read_bytes())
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
