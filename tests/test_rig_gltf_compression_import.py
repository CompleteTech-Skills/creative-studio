"""Offline acceptance tests for the KHR_mesh_quantization predecoder."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rig_errors import RigError
from rig_gltf import read_gltf, scene_graph
from rig_gltf_quantization import predecode_quantization


def _glb(document, binary):
    document = dict(document)
    document['buffers'] = [{'byteLength': len(binary)}]
    encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    payload = binary + b'\0' * (-len(binary) % 4)
    chunks = (struct.pack('<II', len(encoded), 0x4E4F534A) + encoded
              + struct.pack('<II', len(payload), 0x004E4942) + payload)
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks


def _document(position, *, attributes=None, node=None, view_length=None):
    attrs = {'POSITION': 0}
    attrs.update(attributes or {})
    view = {'buffer': 0, 'byteOffset': 0, 'byteLength': view_length or len(position)}
    return {
        'asset': {'version': '2.0'},
        'extensionsUsed': ['KHR_mesh_quantization'],
        'extensionsRequired': ['KHR_mesh_quantization'],
        'bufferViews': [view],
        'accessors': [],
        'meshes': [{'primitives': [{'attributes': attrs, 'mode': 4}]}],
        'nodes': [node or {'mesh': 0}], 'scenes': [{'nodes': [0]}], 'scene': 0,
    }


class QuantizationPredecodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def convert(self, raw, *, limits=None):
        source = self.root / 'source.glb'
        output = self.root / 'decoded.glb'
        source.write_bytes(raw)
        result = predecode_quantization(source, output, limits=limits)
        return source, output, result

    def test_rejects_duplicate_json_keys_with_shared_diagnostic(self):
        binary = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<i2').tobytes()
        doc = _document(binary)
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3')]
        raw = _glb(doc, binary)
        json_length = struct.unpack_from('<I', raw, 12)[0]
        json_data = raw[20:20 + json_length].rstrip(b' ').replace(
            b'"accessors":[{', b'"accessors":[],"accessors":[{', 1)
        json_data += b' ' * (-len(json_data) % 4)
        binary_start = 20 + json_length + 8
        binary_length = struct.unpack_from('<I', raw, binary_start - 8)[0]
        binary_data = raw[binary_start:binary_start + binary_length]
        raw = (struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(json_data) + 8 + len(binary_data))
               + struct.pack('<II', len(json_data), 0x4E4F534A) + json_data
               + struct.pack('<II', len(binary_data), 0x004E4942) + binary_data)
        with self.assertRaises(RigError) as caught:
            self.convert(raw)
        self.assertEqual(caught.exception.report['code'], 'RIG_JSON_DUPLICATE')

    def test_rejects_nonfinite_json_with_shared_diagnostic(self):
        binary = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<i2').tobytes()
        doc = _document(binary)
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3', min=[float('nan'), 0, 0])]
        raw = _glb(doc, binary)
        with self.assertRaises(RigError) as caught:
            self.convert(raw)
        self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')

    def test_signed_extrema_decode_to_float_and_keep_original_digest(self):
        points = np.array([[-32768, 0, 32767], [32767, -32768, 0], [0, 32767, -32768]], dtype='<i2')
        binary = points.tobytes()
        doc = _document(binary)
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3',
                                 normalized=True, min=[-1, -1, -1], max=[1, 1, 1])]
        source, output, result = self.convert(_glb(doc, binary))
        self.assertEqual(result['original_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        with self.assertRaisesRegex(RigError, 'Decode required unsupported extensions'):
            read_gltf(source)
        decoded = read_gltf(output)
        accessor = decoded.json['accessors'][0]
        self.assertEqual(accessor['componentType'], 5126)
        self.assertNotIn('normalized', accessor)
        values = decoded.accessor(0)
        self.assertEqual(values.dtype, np.dtype('float32'))
        np.testing.assert_allclose(values, np.maximum(points.astype(float) / 32767, -1), rtol=0, atol=1e-7)
        self.assertEqual(accessor['min'], [-1.0, -1.0, -1.0])
        self.assertEqual(accessor['max'], [1.0, 1.0, 1.0])
        self.assertNotIn('KHR_mesh_quantization', decoded.json.get('extensionsUsed', []))
        self.assertNotIn('KHR_mesh_quantization', decoded.json.get('extensionsRequired', []))

    def test_unnormalized_positions_preserve_node_scale_and_world_vertices(self):
        points = np.array([[1, 2, 3], [-2, 4, 1], [3, -1, 2]], dtype='<i2')
        binary = points.tobytes()
        doc = _document(binary, node={'mesh': 0, 'scale': [2, 3, 4], 'translation': [5, 6, 7]})
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3',
                                 min=[-2, -1, 1], max=[3, 4, 3])]
        _, output, _ = self.convert(_glb(doc, binary))
        decoded = read_gltf(output)
        actual = decoded.accessor(decoded.json['meshes'][0]['primitives'][0]['attributes']['POSITION'])
        _, worlds, _ = scene_graph(decoded)
        transformed = (worlds[0][:3, :3] @ actual.T).T + worlds[0][:3, 3]
        expected = np.array([[7, 12, 19], [1, 18, 11], [11, 3, 15]], dtype=float)
        np.testing.assert_allclose(transformed, expected, rtol=0, atol=1e-7)

    def test_interleaved_uv_accessor_is_decoded_without_losing_stride(self):
        records = [(1, 2, 3, 0, 255), (-1, 4, 2, 128, 64), (3, 0, -2, 255, 0)]
        binary = b''.join(struct.pack('<hhhBB', *row) for row in records)
        doc = _document(binary)
        doc['bufferViews'][0]['byteStride'] = 8
        doc['accessors'] = [
            dict(bufferView=0, byteOffset=0, componentType=5122, count=3, type='VEC3',
                 min=[-1, 0, -2], max=[3, 4, 3]),
            dict(bufferView=0, byteOffset=6, componentType=5121, count=3, type='VEC2', normalized=True,
                 min=[0, 0], max=[255, 255]),
        ]
        doc['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0'] = 1
        _, output, _ = self.convert(_glb(doc, binary))
        decoded = read_gltf(output)
        primitive = decoded.json['meshes'][0]['primitives'][0]
        np.testing.assert_allclose(decoded.accessor(primitive['attributes']['POSITION']),
                                   [[1, 2, 3], [-1, 4, 2], [3, 0, -2]])
        np.testing.assert_allclose(decoded.accessor(primitive['attributes']['TEXCOORD_0']),
                                   [[0, 1], [128 / 255, 64 / 255], [1, 0]], atol=1e-7)
        uv_accessor = decoded.json['accessors'][primitive['attributes']['TEXCOORD_0']]
        self.assertEqual(uv_accessor['min'], [0.0, 0.0])
        self.assertEqual(uv_accessor['max'], [1.0, 1.0])
        self.assertEqual(decoded.json['bufferViews'][0]['byteStride'], 8)
        self.assertNotEqual(decoded.json['accessors'][primitive['attributes']['POSITION']]['bufferView'], 0)
        self.assertNotEqual(decoded.json['accessors'][primitive['attributes']['TEXCOORD_0']]['bufferView'], 0)

    def test_rejects_view_that_cannot_contain_declared_accessor(self):
        binary = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<i2').tobytes()
        doc = _document(binary, view_length=8)
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3')]
        with self.assertRaises(RigError):
            self.convert(_glb(doc, binary))

    def test_rejects_quantized_position_with_sparse_overrides(self):
        dense = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<i2').tobytes()
        binary = dense + b'\x01\0' + np.array([2, 3, 4], dtype='<i2').tobytes()
        doc = _document(binary)
        doc['bufferViews'].extend([
            dict(buffer=0, byteOffset=len(dense), byteLength=1),
            dict(buffer=0, byteOffset=len(dense) + 2, byteLength=6),
        ])
        doc['accessors'] = [dict(
            bufferView=0, componentType=5122, count=3, type='VEC3',
            sparse=dict(count=1,
                        indices=dict(bufferView=1, componentType=5121),
                        values=dict(bufferView=2)),
        )]
        with self.assertRaises(RigError) as caught:
            self.convert(_glb(doc, binary))
        self.assertEqual(caught.exception.report['code'], 'RIG_GLTF_SPARSE')

    def test_rejects_excessive_declared_count_before_expansion(self):
        binary = np.array([[0, 0, 0]], dtype='<i2').tobytes()
        doc = _document(binary)
        doc['accessors'] = [dict(bufferView=0, componentType=5122, count=3, type='VEC3')]
        with self.assertRaises(RigError):
            self.convert(_glb(doc, binary), limits={'vertices': 2})

    def test_rejects_oversized_source_before_reading_bytes(self):
        source = self.root / 'source.glb'
        source.write_bytes(b'oversized source')
        output = self.root / 'decoded.glb'
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('source read exceeded its limit')):
            with self.assertRaises(RigError) as caught:
                predecode_quantization(source, output, limits={'source_bytes': 4})
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_SOURCE')


if __name__ == '__main__':
    unittest.main()
