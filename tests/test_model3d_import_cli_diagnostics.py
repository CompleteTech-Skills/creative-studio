"""Regression coverage for glTF decoder errors at the public mesh import CLI."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).resolve().parents[1] / 'scripts' / 'model3d.py'
POSITIONS = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
INDICES = struct.pack('<3H', 0, 1, 2)
TRIANGLE_BUFFER = POSITIONS + INDICES


def triangle_document():
    return {
        'asset': {'version': '2.0'},
        'scene': 0,
        'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'translation': [0, 0, 0]}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
        'buffers': [{'byteLength': len(TRIANGLE_BUFFER)}],
        'bufferViews': [
            {'buffer': 0, 'byteLength': len(POSITIONS)},
            {'buffer': 0, 'byteOffset': len(POSITIONS), 'byteLength': len(INDICES)},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
             'min': [0, 0, 0], 'max': [1, 1, 0]},
            {'bufferView': 1, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'},
        ],
    }


def encode_source(document, extension):
    encoded = json.dumps(document).encode('utf-8')
    if extension == 'gltf':
        return encoded
    # GLB aligns both chunks, while the document declares the unpadded buffer size.
    encoded += b' ' * (-len(encoded) % 4)
    binary = TRIANGLE_BUFFER + b'\0' * (-len(TRIANGLE_BUFFER) % 4)
    chunks = (struct.pack('<I4s', len(encoded), b'JSON') + encoded
              + struct.pack('<I4s', len(binary), b'BIN\0') + binary)
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks


def import_mesh(source, destination, scratch):
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8',
           'TMPDIR': str(scratch), 'TEMP': str(scratch), 'TMP': str(scratch)}
    return subprocess.run(
        [sys.executable, str(CLI), 'mesh', 'import', '--file', str(source),
         '--destination', str(destination)],
        env=env, capture_output=True, text=True, encoding='utf-8', timeout=30,
    )


class Model3DImportCLIDiagnosticsTests(unittest.TestCase):
    def assert_triangle_export(self, destination):
        from pygltflib import GLTF2

        exported = GLTF2().load_binary(str(destination / 'model.glb'))
        self.assertEqual(len(exported.meshes), 1)
        self.assertEqual(len(exported.meshes[0].primitives), 1)
        primitive = exported.meshes[0].primitives[0]
        self.assertEqual(primitive.mode, 4)  # TRIANGLES
        indices = exported.accessors[primitive.indices]
        self.assertEqual(indices.count, 3)
        view = exported.bufferViews[indices.bufferView]
        offset = (view.byteOffset or 0) + (indices.byteOffset or 0)
        index_format = {5121: '<3B', 5123: '<3H', 5125: '<3I'}[indices.componentType]
        self.assertCountEqual(struct.unpack_from(index_format, exported.binary_blob(), offset),
                              (0, 1, 2))

    def test_malformed_transform_is_a_clean_cli_refusal(self):
        for extension in ('gltf', 'glb'):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                inputs = root / 'inputs'
                output = root / 'output'
                scratch = root / 'scratch'
                for directory in (inputs, output, scratch):
                    directory.mkdir()

                source = inputs / f'triangle.{extension}'
                document = triangle_document()
                expected_files = {}
                if extension == 'gltf':
                    sidecar = inputs / 'triangle.bin'
                    sidecar.write_bytes(TRIANGLE_BUFFER)
                    expected_files[sidecar.name] = TRIANGLE_BUFFER
                    document['buffers'][0]['uri'] = sidecar.name
                source.write_bytes(encode_source(document, extension))

                control = root / 'control'
                result = import_mesh(source, control, scratch)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                self.assertEqual(json.loads(result.stdout)['export']['triangles'], 1)
                self.assert_triangle_export(control)
                self.assertEqual(list(scratch.iterdir()), [])

                document['nodes'][0]['translation'][2] = 'x'
                expected_files[source.name] = encode_source(document, extension)
                source.write_bytes(expected_files[source.name])
                refused = import_mesh(source, output / 'mesh', scratch)

                self.assertEqual(refused.returncode, 2, refused.stderr)
                self.assertEqual(refused.stdout, '')
                self.assertNotIn('Traceback', refused.stderr)
                report = json.loads(refused.stderr)
                self.assertIs(report['ok'], False)
                self.assertEqual(report['error']['code'], 'RIG_GLTF_DECODE')
                self.assertEqual(report['error']['message'], 'Malformed glTF data: ValueError')
                # Normalize JSON-escaped Windows separators before checking all diagnostic fields.
                diagnostic = json.dumps(report, ensure_ascii=False).replace('\\\\', '/')
                self.assertNotIn(root.as_posix().casefold(), diagnostic.casefold())
                self.assertEqual({path.name: path.read_bytes() for path in inputs.iterdir()},
                                 expected_files)
                self.assertEqual(list(output.iterdir()), [])
                self.assertEqual(list(scratch.iterdir()), [])
