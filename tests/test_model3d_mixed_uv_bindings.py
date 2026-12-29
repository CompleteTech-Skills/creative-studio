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
    def test_exported_uv_bindings_and_import_values_follow_each_part(self):
        geometry, expected = mixed_geometry()
        for fmt in ('glb', 'gltf'):
            with self.subTest(format=fmt), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'export'
                export_mesh(geometry, output, format=fmt)
                document, buffers = decode_export(output / f'model.{fmt}', fmt)

                # Associate each primitive with its source part by its actual
                # POSITION values, independently of exporter mesh ordering.
                primitives = [primitive for mesh in document['meshes']
                              for primitive in mesh['primitives']]
                self.assertEqual(len(primitives), 3)
                exported_by_part = {}
                material_by_part = {}
                for primitive in primitives:
                    pos_accessor = document['accessors'][primitive['attributes']['POSITION']]
                    pos_view = document['bufferViews'][pos_accessor['bufferView']]
                    pos_blob = buffers[pos_view['buffer']]
                    pos_start = pos_view.get('byteOffset', 0) + pos_accessor.get('byteOffset', 0)
                    pos_stride = pos_view.get('byteStride', 12)
                    points = [struct.unpack_from('<3f', pos_blob, pos_start + i * pos_stride)
                              for i in range(pos_accessor['count'])]
                    part = int(round(points[0][0] / 10))
                    self.assertTrue(all(int(round(point[0] / 10)) == part for point in points))
                    expected_keys = {key for key in expected[tuple(float(v) for v in points[0])]}
                    uv_keys = {key for key in primitive['attributes'] if key.startswith('TEXCOORD_')}
                    self.assertEqual(uv_keys, expected_keys)
                    self.assertEqual(primitive['material'], part)
                    material_by_part[part] = primitive['material']
                    for key in uv_keys:
                        actual = read_vec2(document, buffers, primitive['attributes'][key])
                        exported_by_part[(part, key)] = actual

                self.assertEqual(set(material_by_part), {0, 1, 2})
                for part, mesh in enumerate(geometry.meshes):
                    for key, uv in mesh.attributes.items():
                        actual = exported_by_part[(part, key)]
                        for point, pair in zip(mesh.positions, actual):
                            np.testing.assert_array_equal(pair, expected[tuple(point)][key])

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


if __name__ == '__main__':
    unittest.main()
