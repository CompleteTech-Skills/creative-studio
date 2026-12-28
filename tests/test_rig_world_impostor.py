import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_turntable import frame_turntable
from rig_gltf import read_gltf
from rig_import import load_character_model
from world_impostor_billboard import build_card, export_card

NAMES = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')


class ImpostorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.cells = {name: (i % 4, i // 4) for i, name in enumerate(NAMES)}
        self.passes = {}
        for role in ('color', 'normal', 'depth'):
            image = Image.new('RGBA', (16, 8))
            for i, name in enumerate(NAMES):
                x, y = self.cells[name]
                for dy in range(4):
                    for dx in range(4):
                        image.putpixel((x*4+dx, y*4+dy), (i*25, dx*50, dy*50, 255))
            path = root / (role + '.png')
            image.save(path)
            self.passes[role] = {'path': path, 'cells': dict(self.cells)}
        self.framing = frame_turntable([[(-1, 0, 0), (1, 2, 0)]], elevation_deg=0, width=4, height=4)

    def test_card_and_actual_glb(self):
        result = build_card(self.passes, self.framing, direction='SW')
        mesh = result.geometry.meshes[0]
        np.testing.assert_allclose(mesh.positions, [[-1, 0, 0], [1, 0, 0], [1, 2, 0], [-1, 2, 0]])
        np.testing.assert_array_equal(mesh.triangles, [[0, 1, 2], [0, 2, 3]])
        expected = [[.25, 1], [.5, 1], [.5, .5], [.25, .5]]
        np.testing.assert_allclose(mesh.attributes['TEXCOORD_0'], expected)
        self.assertEqual(result.metadata['directions']['SW']['pixel_rect'], [4, 4, 8, 8])
        path = Path(self.tmp.name) / 'card.glb'
        export_card(result, path)
        imported = load_character_model(path)
        self.assertEqual(imported.geometry.images[0].data, self.passes['color']['path'].read_bytes())
        gltf = read_gltf(path)
        prim = gltf.json['meshes'][0]['primitives'][0]
        material = gltf.json['materials'][prim['material']]
        texture = gltf.json['textures'][material['pbrMetallicRoughness']['baseColorTexture']['index']]
        sampler = gltf.json['samplers'][texture['sampler']]
        self.assertEqual(sampler['minFilter'], 9728)
        self.assertEqual(sampler['magFilter'], 9728)
        np.testing.assert_array_equal(gltf.accessor(prim['indices']).reshape(-1, 3), mesh.triangles)
        np.testing.assert_allclose(gltf.accessor(prim['attributes']['POSITION']), mesh.positions)
        uv = gltf.accessor(prim['attributes']['TEXCOORD_0'])
        np.testing.assert_allclose(uv, expected)
        self.assertEqual(len(gltf.json['images']), 1)
        # Sample near each UV corner in image coordinates to detect flips.
        image_record = gltf.json['images'][0]
        view = gltf.json['bufferViews'][image_record['bufferView']]
        encoded = gltf.buffers[view['buffer']][view.get('byteOffset', 0):][:view['byteLength']]
        with Image.open(io.BytesIO(encoded)) as image:
            pixels = [image.getpixel((int((u*.9 + .05*(.25+.5))*16), int((v*.9 + .05*(.5+1))*8))) for u, v in uv]
        self.assertEqual([p[0] for p in pixels], [125]*4)
        self.assertLess(pixels[0][1], pixels[1][1])
        self.assertGreater(pixels[0][2], pixels[3][2])

    def test_oversized_atlas(self):
        framing = frame_turntable([[(-1, 0, 0), (1, 2, 0)]], elevation_deg=0, width=2048, height=2048)
        path = self.passes['color']['path']
        Image.new('1', (8192, 4096)).save(path)
        for descriptor in self.passes.values():
            descriptor['path'] = path
        with self.assertRaises(ValueError):
            build_card(self.passes, framing)

    def test_animated_atlas(self):
        path = Path(self.tmp.name) / 'animated.png'
        Image.new('RGBA', (16, 8), 'red').save(
            path, save_all=True, append_images=[Image.new('RGBA', (16, 8), 'blue')])
        for role in self.passes:
            passes = copy.deepcopy(self.passes)
            passes[role]['path'] = path
            with self.subTest(role=role), self.assertRaises(ValueError):
                build_card(passes, self.framing)

    def test_corrupt_png_end_crc(self):
        path = self.passes['color']['path']
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            build_card(self.passes, self.framing)

    def test_atlas_reads_are_bounded_and_regular(self):
        path = self.passes['color']['path']
        path.write_bytes(b'x' * 33)
        with mock.patch('world_impostor_billboard.ATLAS_BYTE_LIMIT', 32, create=True), \
             mock.patch('world_impostor_billboard._decode_texture') as decode:
            with self.assertRaisesRegex(ValueError, 'byte limit'):
                build_card(self.passes, self.framing)
            decode.assert_not_called()
        directory = Path(self.tmp.name)
        self.passes['color']['path'] = directory
        with self.assertRaises(ValueError):
            build_card(self.passes, self.framing)
        device = Path('/dev/zero')
        if device.exists():
            self.passes['color']['path'] = device
            with self.assertRaisesRegex(ValueError, 'regular'):
                build_card(self.passes, self.framing)

    def test_non_affine_matrix_rejected(self):
        for row in ([0, 0, 0, 0], [0, 0, 1, 1]):
            framing = copy.deepcopy(self.framing)
            framing['views'][0]['world_to_camera'] = [
                *framing['views'][0]['world_to_camera'][:3], row]
            with self.subTest(row=row), self.assertRaises(ValueError):
                build_card(self.passes, framing)

    def test_float32_card_span_must_survive_export(self):
        framing = frame_turntable([[(0, 0, 0), (0, 1e-50, 0)]],
                                  elevation_deg=0, width=4, height=4)
        path = Path(self.tmp.name) / 'collapsed.glb'
        with self.assertRaisesRegex(ValueError, 'span'):
            export_card(build_card(self.passes, framing), path)
        self.assertFalse(path.exists())

    def test_reopened_card_span_must_survive(self):
        framing = frame_turntable([[(-2.5e-8, 0, 0), (2.5e-8, 5e-8, 0)]],
                                  elevation_deg=0, width=4, height=4)
        card = build_card(self.passes, framing)
        path = Path(self.tmp.name) / 'bad.glb'
        from rig_gltf import read_gltf as real_read_gltf
        def corrupt_read(path):
            doc = real_read_gltf(path)
            original = doc.accessor
            position = doc.json['meshes'][0]['primitives'][0]['attributes']['POSITION']
            def accessor(index):
                data = original(index)
                if index == position:
                    data = data.copy()
                    data[:, 0] = 0
                return data
            doc.accessor = accessor
            return doc
        with mock.patch('world_impostor_billboard.read_gltf', side_effect=corrupt_read):
            with self.assertRaises(ValueError):
                export_card(card, path)

    def test_small_card_normals(self):
        framing = frame_turntable([[(-2.5e-7, 0, 0), (2.5e-7, 5e-7, 0)]],
                                  elevation_deg=0, width=4, height=4)
        path = Path(self.tmp.name) / 'small.glb'
        export_card(build_card(self.passes, framing), path)
        gltf = read_gltf(path)
        attributes = gltf.json['meshes'][0]['primitives'][0]['attributes']
        np.testing.assert_array_equal(gltf.accessor(attributes['NORMAL']), [[0, 0, 1]] * 4)

    def test_turntable_edge_roundoff_and_clamping(self):
        framing = frame_turntable([[(0, -.59, 0), (0, 0, 0)]], elevation_deg=0, width=96, height=96)
        self.assertLess(framing['views'][0]['anchor_px'][1], 0)
        for descriptor in self.passes.values():
            Image.new('RGBA', (384, 192)).save(descriptor['path'])
        result = build_card(self.passes, framing)
        self.assertEqual(result.metadata['anchor_px'][1], 0)
        self.assertEqual(result.geometry.meshes[0].positions[2, 1], 0)

    def test_edge_tolerance_on_both_axes(self):
        for axis in (0, 1):
            for edge in (0, 4):
                for distance, accepted in ((5e-8, True), (1e-5, False)):
                    framing = copy.deepcopy(self.framing)
                    value = edge + (-distance if edge == 0 else distance)
                    for view in framing['views']:
                        anchor = list(view['anchor_px'])
                        anchor[axis] = value
                        view['anchor_px'] = anchor
                        matrix = [list(row) for row in view['world_to_camera']]
                        matrix[axis][3] = (value - 2) / framing['pixels_per_unit'] * (1 if axis == 0 else -1)
                        view['world_to_camera'] = matrix
                    with self.subTest(axis=axis, edge=edge, distance=distance):
                        if accepted:
                            self.assertEqual(build_card(self.passes, framing).metadata['anchor_px'][axis], edge)
                        else:
                            with self.assertRaises(ValueError):
                                build_card(self.passes, framing)

    def test_off_center_pivot_and_all_directions(self):
        framing = frame_turntable([[(-1, 0, 0), (1, 1, 0)]], elevation_deg=0, width=4, height=4)
        self.assertEqual(framing['views'][0]['anchor_px'], (2, 3))
        for index, direction in enumerate(NAMES):
            result = build_card(self.passes, framing, direction=direction)
            mesh = result.geometry.meshes[0]
            np.testing.assert_allclose(mesh.positions, [[-1, -.5, 0], [1, -.5, 0], [1, 1.5, 0], [-1, 1.5, 0]])
            uv = mesh.attributes['TEXCOORD_0']
            x, y = self.cells[direction]
            self.assertEqual(result.metadata['directions'][direction]['pixel_rect'], [x*4, y*4, x*4+4, y*4+4])
            with Image.open(io.BytesIO(result.geometry.images[0].data)) as image:
                center = uv.mean(axis=0)
                self.assertEqual(image.getpixel((int(center[0]*16), int(center[1]*8)))[0], index*25)

    def test_invalid_inputs(self):
        cases = []
        missing = copy.deepcopy(self.passes); del missing['depth']['cells']['N']; cases.append((missing, self.framing))
        shifted = copy.deepcopy(self.passes); shifted['normal']['cells']['N'], shifted['normal']['cells']['E'] = shifted['normal']['cells']['E'], shifted['normal']['cells']['N']; cases.append((shifted, self.framing))
        duplicate = copy.deepcopy(self.passes); duplicate['color']['cells']['N'] = duplicate['color']['cells']['E']; cases.append((duplicate, self.framing))
        bad_frame = copy.deepcopy(self.framing); bad_frame['views'][1]['anchor_px'] = (0, 0); cases.append((self.passes, bad_frame))
        bad_frame = copy.deepcopy(self.framing); bad_frame['pixels_per_unit'] = float('nan'); cases.append((self.passes, bad_frame))
        wrong = Path(self.tmp.name)/'wrong.png'; Image.new('RGBA', (15, 8)).save(wrong)
        mismatch = copy.deepcopy(self.passes); mismatch['depth']['path'] = wrong; cases.append((mismatch, self.framing))
        for passes, framing in cases:
            with self.subTest(passes=passes, framing=framing), self.assertRaises(ValueError):
                build_card(passes, framing, direction='N')
        with self.assertRaises(ValueError): build_card(self.passes, self.framing, direction='bad')


if __name__ == '__main__':
    unittest.main()
