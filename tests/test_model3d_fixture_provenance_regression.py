"""Fixture provenance remains attached through Model3D mesh interchange."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_interchange import export_mesh
from model3d_mesh_import import import_mesh
from model3d_coordinates import conversion_matrix, transform_geometry
from rig_gltf import export_geometry
from rig_jobs import create_run
from rig_models import Geometry, Mesh


def triangle_geometry():
    return Geometry([Mesh('body', np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                          np.array([[0, 1, 2]]), name='Body')], [{}])


def marked_source(path, format, marker):
    export_geometry(triangle_geometry(), path, provenance={'fixture': True} if marker == 'hatchSource' else None)
    if marker == 'hatchRig':
        if format == 'glb':
            payload = path.read_bytes()
            offset = 12
            chunks = []
            while offset < len(payload):
                size, kind = struct.unpack_from('<II', payload, offset)
                offset += 8
                chunks.append((kind, payload[offset:offset + size]))
                offset += size
            document = json.loads(chunks[0][1].rstrip(b' \t\r\n\0'))
            document['asset']['extras'] = {'hatchRig': {'fixture': True}}
            encoded = json.dumps(document, separators=(',', ':')).encode()
            encoded += b' ' * (-len(encoded) % 4)
            body = struct.pack('<II', len(encoded), 0x4E4F534A) + encoded
            for kind, chunk in chunks[1:]:
                body += struct.pack('<II', len(chunk), kind) + chunk
            path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body)
        else:
            document = json.loads(path.read_text(encoding='utf-8'))
            document['asset']['extras'] = {'hatchRig': {'fixture': True}}
            path.write_text(json.dumps(document), encoding='utf-8')


class FixtureProvenanceRegressionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_hatch_rig_and_source_survive_every_gltf_format_pair_and_create_run(self):
        for marker in ('hatchRig', 'hatchSource'):
            for input_format in ('glb', 'gltf'):
                for output_format in ('glb', 'gltf'):
                    with self.subTest(marker=marker, input=input_format, output=output_format):
                        source = self.root / f'{marker}-{input_format}.{input_format}'
                        marked_source(source, input_format, marker)
                        with import_mesh(source) as imported:
                            self.assertTrue(all(mesh.fixture for mesh in imported.model.geometry.meshes))
                            exported_geometry = imported.model.geometry
                            destination = self.root / f'export-{marker}-{input_format}-{output_format}'
                            export_mesh(exported_geometry, destination, format=output_format)
                        reopened = self.root / f'export-{marker}-{input_format}-{output_format}' / f'model.{output_format}'
                        with import_mesh(reopened) as roundtrip:
                            self.assertTrue(roundtrip.model.report['fixture'])
                            self.assertTrue(all(mesh.fixture for mesh in roundtrip.model.geometry.meshes))
                        rig = create_run(reopened, self.root / f'run-{marker}-{input_format}-{output_format}')
                        self.assertTrue(rig.manifest['source']['fixture'])

    def test_transformed_copy_and_crease_split_keep_the_mark(self):
        source = self.root / 'marked.gltf'
        marked_source(source, 'gltf', 'hatchSource')
        with import_mesh(source) as imported:
            source_mesh = deepcopy(imported.model.geometry.meshes[0])
            source_mesh.positions = np.array([[0., 0., 0.], [1., 0., 0.],
                                              [0., 1., 0.], [0., 0., 1.]])
            source_mesh.triangles = np.array([[0, 1, 2], [1, 0, 3]])
            source_mesh.attributes = {}
            source_mesh.morphs = {}
            source_mesh.morph_defaults = {}
            copied = Geometry([source_mesh], [{}])
            transformed = transform_geometry(copied, conversion_matrix(unit_scale=2., translation=(3., 0., 0.)))
            self.assertTrue(transformed.meshes[0].fixture)
            self.assertFalse(np.array_equal(transformed.meshes[0].positions, copied.meshes[0].positions))
            out = self.root / 'creased'
            export_mesh(transformed, out, format='glb', crease_angle_deg=30)
        with import_mesh(out / 'model.glb') as reopened:
            self.assertTrue(reopened.model.report['fixture'])
            self.assertGreater(len(reopened.model.geometry.meshes[0].positions), 4)

    def test_mixed_geometry_can_export_its_clean_component_without_mark(self):
        marked = Mesh('marked', np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                      np.array([[0, 1, 2]]), name='Marked')
        clean = deepcopy(marked)
        clean.id = 'clean'
        clean.name = 'Clean'
        marked.fixture = True
        mixed = Geometry([marked, clean], [{}])
        export_mesh(mixed, self.root / 'mixed', format='gltf')
        with import_mesh(self.root / 'mixed/model.gltf') as reopened:
            self.assertTrue(reopened.model.report['fixture'])
        export_mesh(Geometry([deepcopy(clean)], [{}]), self.root / 'clean', format='gltf')
        with import_mesh(self.root / 'clean/model.gltf') as reopened:
            self.assertFalse(reopened.model.report['fixture'])

    def test_unmarked_export_bytes_match_original_encoder(self):
        geometry = triangle_geometry()
        for format in ('glb', 'gltf'):
            with self.subTest(format=format):
                expected = self.root / f'expected.{format}'
                export_geometry(geometry, expected)
                export_mesh(geometry, self.root / f'actual-{format}', format=format)
                actual = self.root / f'actual-{format}' / f'model.{format}'
                self.assertEqual(actual.read_bytes(), expected.read_bytes())


if __name__ == '__main__':
    unittest.main()
