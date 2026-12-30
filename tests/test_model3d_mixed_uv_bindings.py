"""Mixed per-part UV bindings survive native glTF export and import."""
import base64
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model3d_interchange import export_mesh
from model3d_mesh_import import import_mesh
from rig_models import Geometry, Mesh


def mixed_geometry():
    positions = [
        np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
        np.array([[10., 0., 0.], [11., 0., 0.], [10., 1., 0.]]),
        np.array([[20., 0., 0.], [21., 0., 0.], [20., 1., 0.]]),
    ]
    uv0 = np.array([[.125, .25], [.375, .5], [.625, .75]])
    uv1 = np.array([[.875, .125], [.625, .375], [.375, .625]])
    # Deliberately insert set one before set zero on the dual-set part.
    attributes = [
        {'TEXCOORD_1': uv1.copy(), 'TEXCOORD_0': uv0.copy()},
        {},
        {'TEXCOORD_0': np.array([[.25, .875], [.5, .625], [.75, .375]])},
    ]
    meshes = [Mesh(f'part-{i}', points, np.array([[0, 1, 2]]), material=i,
                   attributes=attributes[i], name=f'Part {i}')
              for i, points in enumerate(positions)]
    materials = [{'name': f'Material {i}'} for i in range(3)]
    expected = {tuple(point): {key: value[row].copy() for key, value in attributes[index].items()}
                for index, points in enumerate(positions)
                for row, point in enumerate(points)}
    return Geometry(meshes, materials), expected


def decode_export(path, fmt):
    """Read glTF JSON and its buffer using only the Python standard library."""
    if fmt == 'glb':
        raw = path.read_bytes()
        magic, version, total = struct.unpack_from('<4sII', raw)
        if magic != b'glTF' or version != 2 or total != len(raw):
            raise AssertionError('invalid GLB header')
        offset = 12
        document = binary = None
        while offset < len(raw):
            length, kind = struct.unpack_from('<II', raw, offset)
            offset += 8
            payload = raw[offset:offset + length]
            if len(payload) != length:
                raise AssertionError('truncated GLB chunk')
            offset += length
            if kind == 0x4E4F534A:
                document = json.loads(payload.decode('utf-8').rstrip(' \t\r\n\0'))
            elif kind == 0x004E4942:
                binary = payload
        if document is None or binary is None:
            raise AssertionError('GLB is missing JSON or BIN chunk')
        buffers = [binary]
    else:
        document = json.loads(path.read_text(encoding='utf-8'))
        buffers = []
        for item in document['buffers']:
            uri = item['uri']
            prefix, separator, encoded = uri.partition(',')
            if not separator or not prefix.endswith(';base64'):
                raise AssertionError('expected embedded base64 glTF buffer')
            buffers.append(base64.b64decode(encoded, validate=True))
    return document, buffers


def read_vec2(document, buffers, accessor_index):
    accessor = document['accessors'][accessor_index]
    if accessor['componentType'] != 5126 or accessor['type'] != 'VEC2':
        raise AssertionError('UV accessor is not float VEC2')
    view = document['bufferViews'][accessor['bufferView']]
    blob = buffers[view['buffer']]
    start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    stride = view.get('byteStride', 8)
    return [struct.unpack_from('<2f', blob, start + i * stride)
            for i in range(accessor['count'])]


class MixedUVBindingTests(unittest.TestCase):
    def assert_export_bindings(self, document, buffers, geometry, expected):
        primitives = [primitive for mesh in document['meshes']
                      for primitive in mesh['primitives']]
        self.assertEqual(len(primitives), len(geometry.meshes))
        seen_parts = set()
        seen_positions = set()
        for primitive in primitives:
            pos_accessor = document['accessors'][primitive['attributes']['POSITION']]
            pos_view = document['bufferViews'][pos_accessor['bufferView']]
            pos_blob = buffers[pos_view['buffer']]
            pos_start = pos_view.get('byteOffset', 0) + pos_accessor.get('byteOffset', 0)
            pos_stride = pos_view.get('byteStride', 12)
            points = [struct.unpack_from('<3f', pos_blob, pos_start + i * pos_stride)
                      for i in range(pos_accessor['count'])]
            self.assertTrue(points)
            part = int(round(points[0][0] / 10))
            self.assertIn(part, range(len(geometry.meshes)))
            self.assertNotIn(part, seen_parts)
            seen_parts.add(part)
            source_points = {tuple(point) for point in geometry.meshes[part].positions}
            self.assertEqual(len(points), len(source_points))
            self.assertEqual(set(points), source_points)
            seen_positions.update(points)
            expected_keys = set(expected[points[0]])
            uv_keys = {key for key in primitive['attributes'] if key.startswith('TEXCOORD_')}
            self.assertEqual(uv_keys, expected_keys)
            material = document['materials'][primitive['material']]
            self.assertEqual(material['name'], geometry.materials[geometry.meshes[part].material]['name'])
            for key in uv_keys:
                actual = read_vec2(document, buffers, primitive['attributes'][key])
                self.assertEqual(len(actual), len(points))
                for point, pair in zip(points, actual):
                    np.testing.assert_array_equal(pair, expected[point][key])
        self.assertEqual(seen_parts, set(range(len(geometry.meshes))))
        self.assertEqual(seen_positions, set(expected))

    def test_exported_uv_bindings_and_import_values_follow_each_part(self):
        geometry, expected = mixed_geometry()
        for fmt in ('glb', 'gltf'):
            with self.subTest(format=fmt), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'export'
                export_mesh(geometry, output, format=fmt)
                document, buffers = decode_export(output / f'model.{fmt}', fmt)
                self.assert_export_bindings(document, buffers, geometry, expected)

                with import_mesh(output / f'model.{fmt}') as imported:
                    imported_by_position = {
                        tuple(point): (mesh.attributes, row)
                        for mesh in imported.model.geometry.meshes
                        for row, point in enumerate(mesh.positions)
                    }
                    self.assertEqual(set(imported_by_position), set(expected))
                    for point, channels in expected.items():
                        actual_channels, row = imported_by_position[point]
                        self.assertEqual({key for key in actual_channels if key.startswith('TEXCOORD_')},
                                         set(channels))
                        for key, pair in channels.items():
                            np.testing.assert_array_equal(actual_channels[key][row], pair)


    def test_binding_check_handles_reordered_rows_and_rejects_mismatches(self):
        geometry, expected = mixed_geometry()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'export'
            export_mesh(geometry, output, format='gltf')
            document, original = decode_export(output / 'model.gltf', 'gltf')
            buffers = [bytearray(blob) for blob in original]
            primitive = document['meshes'][0]['primitives'][0]

            def swap_rows(attribute):
                accessor = document['accessors'][primitive['attributes'][attribute]]
                view = document['bufferViews'][accessor['bufferView']]
                width = 12 if attribute == 'POSITION' else 8
                stride = view.get('byteStride', width)
                start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
                blob = buffers[view['buffer']]
                first = bytes(blob[start:start + width])
                second = bytes(blob[start + stride:start + stride + width])
                blob[start:start + width] = second
                blob[start + stride:start + stride + width] = first

            swap_rows('POSITION')
            with self.assertRaises(AssertionError):
                self.assert_export_bindings(document, buffers, geometry, expected)
            for key in ('TEXCOORD_0', 'TEXCOORD_1'):
                swap_rows(key)
            self.assert_export_bindings(document, buffers, geometry, expected)

            accessor = document['accessors'][primitive['attributes']['TEXCOORD_0']]
            accessor['count'] -= 1
            with self.assertRaises(AssertionError):
                self.assert_export_bindings(document, buffers, geometry, expected)
            accessor['count'] += 1
            pos_accessor = document['accessors'][primitive['attributes']['POSITION']]
            pos_accessor['count'] -= 1
            with self.assertRaises(AssertionError):
                self.assert_export_bindings(document, buffers, geometry, expected)

    def test_binding_check_rejects_swapped_material_names(self):
        geometry, expected = mixed_geometry()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'export'
            export_mesh(geometry, output, format='gltf')
            document, buffers = decode_export(output / 'model.gltf', 'gltf')
            document['materials'][0], document['materials'][2] = (
                document['materials'][2], document['materials'][0])
            with self.assertRaises(AssertionError):
                self.assert_export_bindings(document, buffers, geometry, expected)


if __name__ == '__main__':
    unittest.main()
