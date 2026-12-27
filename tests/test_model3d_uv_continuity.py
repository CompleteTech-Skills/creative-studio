"""UV semantic continuity at the geometry, publication and import boundaries."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model3d_interchange import export_mesh
from model3d_mesh_import import import_mesh
from rig_errors import RigError
from rig_models import Geometry, Mesh, validate_geometry

VALIDATOR = Path(os.environ.get('HATCH_GLTF_VALIDATOR_ROOT', ROOT / 'tools/rig/node_modules/gltf-validator'))


def geometry(layouts):
    meshes = []
    for index, sets in enumerate(layouts):
        attributes = {f'TEXCOORD_{n}': np.array([[0., 0.], [1., 0.], [0., 1.]]) for n in sets}
        meshes.append(Mesh(f'part-{index}', np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                           np.array([[0, 1, 2]]), material=index % 2, attributes=attributes,
                           name=f'Part {index}'))
    return Geometry(meshes, [{'name': 'first'}, {'name': 'second'}])


def independent_file(root, fmt, count):
    # Construct an independent document and buffer rather than using the exporter.
    data = struct.pack('<9f3H2x6f', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2,
                       0, 0, 1, 0, 0, 1)
    primitives = [{'attributes': {'POSITION': 0, ('TEXCOORD_1' if i == count - 1 else 'TEXCOORD_0'): 2},
                   'indices': 1, 'material': i % 2} for i in range(count)]
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
           'nodes': [{'mesh': 0}], 'meshes': [{'primitives': primitives}],
           'materials': [{'name': 'first'}, {'name': 'second'}],
           'buffers': [{'byteLength': len(data)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36},
                           {'buffer': 0, 'byteOffset': 36, 'byteLength': 6},
                           {'buffer': 0, 'byteOffset': 44, 'byteLength': 24}],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                          'min': [0, 0, 0], 'max': [1, 1, 0]},
                         {'bufferView': 1, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'},
                         {'bufferView': 2, 'componentType': 5126, 'count': 3, 'type': 'VEC2'}]}
    path = root / ('input.' + fmt)
    if fmt == 'gltf':
        doc['buffers'][0]['uri'] = 'data.bin'
        (root / 'data.bin').write_bytes(data)
        path.write_text(json.dumps(doc), encoding='utf-8')
    else:
        encoded = json.dumps(doc, separators=(',', ':')).encode()
        encoded += b' ' * (-len(encoded) % 4)
        path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(encoded) + 8 + len(data))
                         + struct.pack('<I4s', len(encoded), b'JSON') + encoded
                         + struct.pack('<I4s', len(data), b'BIN\0') + data)
    return path


# SHA-256 of model bytes from the pre-change exporter (glTF embeds its buffer).
BASELINE = {
    (0, 'glb'): {'model.glb': '56cb2108cc98b748ce7dcb3ed7349ca8952ab721bb861927e3bc7c152cf943fb'},
    (0, 'gltf'): {'model.gltf': '0dcc9407e58ffd78eb96f4c96067b4da0d656ef1b94b4e76eb6ef0569f388fe2'},
    (1, 'glb'): {'model.glb': '7552f8b2875c5f0e8a86d830c67f6767e6064409ddfe1955ab0c2bf14dd27d76'},
    (1, 'gltf'): {'model.gltf': '7c1f20392560813864ae5d5b4563638cb0feb98a3e6f6ce44f3329bfa574dfef'},
    (2, 'glb'): {'model.glb': 'cd8a46250274da60b96d39ae780a1cca100d6bb821994ac2675fababbdba7e7d'},
    (2, 'gltf'): {'model.gltf': 'ce4f23273773b4e1eb114978d7b1a77275b45dcc68328e3a192506a853269d68'},
}


class UVContinuityTests(unittest.TestCase):
    def test_invalid_geometry_and_exports_reject_before_publication(self):
        for layouts in [([1],), ([0], [1]), ([1], [0, 1])]:
            for fmt in ('glb', 'gltf'):
                with self.subTest(layouts=layouts, fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                    value = geometry(layouts)
                    bad = next(m.id for m in value.meshes if set(m.attributes) == {'TEXCOORD_1'})
                    for operation in (lambda: validate_geometry(value),
                                      lambda: export_mesh(value, Path(tmp) / 'out', format=fmt)):
                        with self.assertRaises(RigError) as caught:
                            operation()
                        self.assertEqual(caught.exception.report['asset'], bad)
                        self.assertIn(bad, str(caught.exception))
                        self.assertIn('TEXCOORD_0', str(caught.exception))
                    self.assertFalse((Path(tmp) / 'out').exists())
                    self.assertEqual([m.material for m in value.meshes], [i % 2 for i in range(len(layouts))])

    def test_independent_malformed_files_are_rejected_on_import(self):
        for fmt in ('glb', 'gltf'):
            for count in (1, 2):
                with self.subTest(fmt=fmt, count=count), tempfile.TemporaryDirectory() as tmp:
                    source = independent_file(Path(tmp), fmt, count)
                    with self.assertRaises(RigError) as caught:
                        with import_mesh(source):
                            pass
                    self.assertEqual(caught.exception.report['asset'], f'mesh-0-{count - 1}')
                    self.assertIn(f'mesh-0-{count - 1}', str(caught.exception))
                    self.assertIn('TEXCOORD_0', str(caught.exception))

    def test_valid_layouts_match_prechange_bytes_and_import(self):
        for count in (0, 1, 2):
            for fmt in ('glb', 'gltf'):
                with self.subTest(count=count, fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / 'out'
                    value = geometry([list(range(count)), list(range(count))])
                    export_mesh(value, out, format=fmt)
                    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in out.iterdir() if p.name in ('model.glb', 'model.gltf', 'model.bin')}
                    self.assertEqual(actual, BASELINE[(count, fmt)])
                    with import_mesh(out / ('model.' + fmt)) as snapshot:
                        meshes = snapshot.model.geometry.meshes
                        self.assertEqual([{key for key in m.attributes if key.startswith('TEXCOORD_')} for m in meshes],
                                         [set(f'TEXCOORD_{i}' for i in range(count))] * 2)
                        self.assertEqual([m.material for m in meshes], [0, 1])

    @unittest.skipUnless(shutil.which('node') and (VALIDATOR / 'package.json').is_file(),
                         'Requires the pinned offline Khronos glTF validator')
    def test_khronos_accepts_valid_layouts(self):
        for count in (0, 1, 2):
            for fmt in ('glb', 'gltf'):
                with self.subTest(count=count, fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / 'out'
                    export_mesh(geometry([list(range(count)), list(range(count))]), out, format=fmt)
                    result = subprocess.run(['node', str(ROOT / 'scripts/rig_validate_gltf.cjs'),
                                             str(out / ('model.' + fmt))], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(json.loads(result.stdout)['issues']['numErrors'], 0)


if __name__ == '__main__':
    unittest.main()
