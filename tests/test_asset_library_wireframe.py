"""Pixel-level checks for exact-version local mesh contact sheets."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_wireframe import render_contact_sheet
from rig_errors import RigError

class AssetLibraryWireframeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.base = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())

    def register_obj(self, asset_id, version, payload):
        path = self.root / f'{asset_id}.obj'
        path.write_bytes(payload)
        entry = 'mesh/model.obj'
        item = file_record(path, entry, 'geometry')
        license_path = self.root / f'{asset_id}-license.txt'
        license_path.write_bytes((ROOT / 'examples/asset-library-foundation/source/license.txt').read_bytes())
        license_item = file_record(license_path, 'source/license.txt', 'license')
        manifest = deepcopy(self.base)
        manifest['identity'].update(id=asset_id, slug=asset_id, name=asset_id.title())
        manifest['version'] = version
        manifest['files'] = [item, license_item]
        manifest['publication']['inventory'] = [entry, 'source/license.txt']
        manifest['provenance'].update(sources=[item], license_evidence=[license_item], fixture=True)
        return self.library.register(seal(manifest), {entry: path, 'source/license.txt': license_path}), entry, path

    def test_three_views_decode_pixels_and_repeat_for_two_asymmetric_registered_meshes(self):
        # The second mesh changes both silhouette and height, so orientation
        # projections must be derived from imported geometry rather than labels.
        meshes = (
            ('asym-one', '1.0.0', b'o asym_one\nv 0 0 0\nv 3 0 0\nv 0 2 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n'),
            ('asym-two', '1.0.0', b'o asym_two\nv 0 0 0\nv 4 0 0\nv 0 1 0\nv 0 0 2\nv 1 1 1\nf 1 2 3\nf 1 4 2\nf 1 3 5\nf 2 5 4\nf 3 4 5\n'),
        )
        outputs = []
        for asset_id, version, payload in meshes:
            ref, entry, _ = self.register_obj(asset_id, version, payload)
            dest_a, dest_b = self.root / f'{asset_id}-a.png', self.root / f'{asset_id}-b.png'
            first = render_contact_sheet(self.library, ref, entry, dest_a, width=600, height=240)
            second = render_contact_sheet(self.library, ref, entry, dest_b, width=600, height=240)
            self.assertEqual(first['source_sha256'], hashlib.sha256(payload).hexdigest())
            self.assertEqual(first['asset_ref'], ref)
            self.assertEqual(first['entry'], entry)
            self.assertTrue(first['fixture'])
            self.assertEqual(first['image_sha256'], hashlib.sha256(dest_a.read_bytes()).hexdigest())
            self.assertEqual(first['image_sha256'], second['image_sha256'])
            self.assertEqual(first['projections'], second['projections'])
            self.assertEqual(len(first['projections']), 3)
            self.assertEqual([p['orientation'] for p in first['projections']], ['front', 'side', 'oblique'])
            with Image.open(dest_a) as image:
                image.load()
                self.assertEqual(image.size, (600, 240))
                self.assertEqual(image.format, 'PNG')
                pixels = list(image.convert('RGB').get_flattened_data())
                self.assertGreater(sum(pixel != (251, 251, 251) for pixel in pixels), 100)
            if asset_id == 'asym-one':
                front, side, oblique = first['projections']
                self.assertAlmostEqual(front['bounds'][2] - front['bounds'][0], 3.0)
                self.assertAlmostEqual(front['bounds'][3] - front['bounds'][1], 2.0)
                self.assertAlmostEqual(side['bounds'][2] - side['bounds'][0], 1.0)
                self.assertAlmostEqual(side['bounds'][3] - side['bounds'][1], 2.0)
                self.assertNotEqual(oblique['bounds'], front['bounds'])
            self.assertTrue(first.get('limitations'))
            outputs.append(dest_a.read_bytes())
        self.assertNotEqual(outputs[0], outputs[1])

    def test_shared_edges_are_drawn_once_and_flat_mesh_succeeds(self):
        payload = b'o flat\nv 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n'
        ref, entry, _ = self.register_obj('flat', '1.0.0', payload)
        out = self.root / 'flat.png'
        result = render_contact_sheet(self.library, ref, entry, out, width=600, height=240)
        self.assertTrue(out.is_file())
        self.assertIn('edge_count', result)
        # Two triangles have five unique undirected edges; their shared diagonal
        # must not be rasterized twice.
        self.assertEqual(result['edge_count'], 5)
        self.assertTrue(any(p.get('flat') for p in result['projections']))

    def test_oversized_work_and_damaged_registered_source_preserve_previous_output(self):
        payload = b'o limited\nv 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n'
        ref, entry, _ = self.register_obj('limited', '1.0.0', payload)
        out = self.root / 'protected.png'
        out.write_bytes(b'previous image')
        with self.assertRaises(RigError):
            render_contact_sheet(self.library, ref, entry, out, width=1000, height=1000, max_edges=2)
        self.assertEqual(out.read_bytes(), b'previous image')

        # Simulate damaged bytes returned at the AssetLibrary boundary. The
        # canonical importer must reject the digest mismatch before publication.
        with patch.object(self.library, 'read_file', return_value=payload + b'changed'):
            with self.assertRaises(RigError):
                render_contact_sheet(self.library, ref, entry, out)
        self.assertEqual(out.read_bytes(), b'previous image')


if __name__ == '__main__':
    unittest.main()
